"""
Pure-Graph Multi-Task GINE + Virtual Node (MultiTask_GINE_VN) on Official Stanford OGB
ogbg-molpcba (437,929 molecules, 128 biological assays, official Bemis-Murcko scaffold split).

Zero Fingerprints / Zero RDKit Features:
  - Uses ONLY official OGB AtomEncoder(9 features) + BondEncoder(3 features) + molecular graph topology.
  - Serves as both our flagship message-passing GNN paradigm AND the exact Abl_NoFingerprints control.
  - 100% vectorized GPU graph batching from data/molpcba_graphs_packed.npz (<400 MB VRAM).
  - Trains 5 independent seeds (42..46) with BF16 AMP + EMA + cosine annealing; checkpoints every seed
    to results/ckpt_gine_vn_s{seed}.npz (val_logits, test_logits).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ogb.graphproppred import Evaluator
from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder

from molpcba_data import DATA_DIR, eval_molpcba_ap

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PackedGPUGraphStore:
    """All 437,929 OGB molecular graphs resident in compact GPU tensors (~380 MB VRAM)."""

    def __init__(self, npz_path: Path, device: torch.device):
        t0 = time.time()
        d = np.load(npz_path, allow_pickle=False)
        self.device = device
        self.node_x = torch.from_numpy(d["node_x"]).to(device)        # int16 [N_atoms, 9]
        self.edge_src = torch.from_numpy(d["edge_src"]).to(device)    # int16 [N_edges]
        self.edge_dst = torch.from_numpy(d["edge_dst"]).to(device)    # int16 [N_edges]
        self.edge_attr = torch.from_numpy(d["edge_attr"]).to(device)  # uint8 [N_edges, 3]
        self.node_ptr = torch.from_numpy(d["node_ptr"]).to(device)    # int64 [N_graphs + 1]
        self.edge_ptr = torch.from_numpy(d["edge_ptr"]).to(device)    # int64 [N_graphs + 1]
        vram_mb = (
            self.node_x.nbytes + self.edge_src.nbytes + self.edge_dst.nbytes
            + self.edge_attr.nbytes + self.node_ptr.nbytes + self.edge_ptr.nbytes
        ) / 1e6
        print(f"[GPUGraphStore] Loaded {len(self.node_ptr)-1:,} graphs onto {device} ({vram_mb:.1f} MB) in {time.time()-t0:.1f}s", flush=True)

    def collate_gpu(self, graph_ids_t: torch.Tensor):
        B = graph_ids_t.numel()
        n_starts = self.node_ptr[graph_ids_t]
        n_counts = self.node_ptr[graph_ids_t + 1] - n_starts
        tot_n = int(n_counts.sum().item())

        batch_vec = torch.repeat_interleave(torch.arange(B, device=self.device, dtype=torch.long), n_counts)
        n_cum = torch.cumsum(n_counts, dim=0)
        n_batch_starts = n_cum - n_counts
        local_n = torch.arange(tot_n, device=self.device, dtype=torch.long) - torch.repeat_interleave(n_batch_starts, n_counts)
        global_n_idx = torch.repeat_interleave(n_starts, n_counts) + local_n
        node_x = self.node_x[global_n_idx].long()

        e_starts = self.edge_ptr[graph_ids_t]
        e_counts = self.edge_ptr[graph_ids_t + 1] - e_starts
        tot_e = int(e_counts.sum().item())
        if tot_e > 0:
            e_cum = torch.cumsum(e_counts, dim=0)
            e_batch_starts = e_cum - e_counts
            local_e = torch.arange(tot_e, device=self.device, dtype=torch.long) - torch.repeat_interleave(e_batch_starts, e_counts)
            global_e_idx = torch.repeat_interleave(e_starts, e_counts) + local_e
            node_shift = torch.repeat_interleave(n_batch_starts, e_counts)
            edge_src = self.edge_src[global_e_idx].long() + node_shift
            edge_dst = self.edge_dst[global_e_idx].long() + node_shift
            edge_attr = self.edge_attr[global_e_idx].long()
        else:
            edge_src = torch.empty(0, dtype=torch.long, device=self.device)
            edge_dst = torch.empty(0, dtype=torch.long, device=self.device)
            edge_attr = torch.empty((0, 3), dtype=torch.long, device=self.device)
        return node_x, edge_src, edge_dst, edge_attr, batch_vec, B


class GINEConvLayer(nn.Module):
    def __init__(self, emb_dim: int, dropout: float = 0.2):
        super().__init__()
        self.bond_enc = BondEncoder(emb_dim=emb_dim)
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, 2 * emb_dim),
            nn.BatchNorm1d(2 * emb_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * emb_dim, emb_dim),
            nn.BatchNorm1d(emb_dim),
        )

    def forward(self, h: torch.Tensor, edge_src: torch.Tensor, edge_dst: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        agg = torch.zeros_like(h)
        if edge_src.numel() > 0:
            e = self.bond_enc(edge_attr).to(h.dtype)
            msg = F.relu(h[edge_src] + e).to(h.dtype)
            agg.index_add_(0, edge_dst, msg)
        out = self.mlp((1.0 + self.eps.to(h.dtype)) * h + agg)
        return F.silu(out + h).to(h.dtype)


class MultiTaskGINEVirtualNode(nn.Module):
    """5-Layer GINE + Virtual Node with Multi-Scale Mean+Max+VN Readout across 128 assays."""

    def __init__(self, emb_dim: int = 300, num_layers: int = 5, dropout: float = 0.25, num_tasks: int = 128):
        super().__init__()
        self.atom_enc = AtomEncoder(emb_dim=emb_dim)
        self.num_layers = num_layers
        self.dropout = dropout
        self.convs = nn.ModuleList([GINEConvLayer(emb_dim, dropout=dropout * 0.7) for _ in range(num_layers)])
        self.vn_emb = nn.Embedding(1, emb_dim)
        nn.init.zeros_(self.vn_emb.weight)
        self.vn_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(emb_dim, 2 * emb_dim),
                nn.BatchNorm1d(2 * emb_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(2 * emb_dim, emb_dim),
                nn.BatchNorm1d(emb_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
            )
            for _ in range(num_layers - 1)
        ])
        self.head = nn.Sequential(
            nn.LayerNorm(emb_dim * 3),
            nn.Linear(emb_dim * 3, 512),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(512, num_tasks),
        )

    def forward(self, node_x, edge_src, edge_dst, edge_attr, batch_vec, B: int):
        h = self.atom_enc(node_x)
        vn = self.vn_emb.weight[0].unsqueeze(0).expand(B, -1).to(h.dtype)

        for l in range(self.num_layers):
            h = h + vn[batch_vec].to(h.dtype)
            h = self.convs[l](h, edge_src, edge_dst, edge_attr)
            if l < self.num_layers - 1:
                sum_pool = torch.zeros((B, h.size(1)), device=h.device, dtype=h.dtype)
                sum_pool.index_add_(0, batch_vec, h)
                vn = (vn + self.vn_mlps[l](sum_pool + vn.to(h.dtype)).to(vn.dtype))

        # Dual Mean + Max + Virtual Node Readout
        sum_pool = torch.zeros((B, h.size(1)), device=h.device, dtype=h.dtype)
        sum_pool.index_add_(0, batch_vec, h)
        counts = torch.zeros((B, 1), device=h.device, dtype=h.dtype)
        counts.index_add_(0, batch_vec, torch.ones((h.size(0), 1), device=h.device, dtype=h.dtype))
        mean_pool = sum_pool / counts.clamp(min=1.0)

        max_pool = torch.full((B, h.size(1)), -1e4, device=h.device, dtype=h.dtype)
        max_pool.scatter_reduce_(0, batch_vec.unsqueeze(1).expand_as(h), h, reduce="amax", include_self=True)

        g_rep = torch.cat([mean_pool, max_pool, vn], dim=1)
        return self.head(g_rep)


@torch.no_grad()
def predict_gnn(model: nn.Module, store: PackedGPUGraphStore, idx: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    model.eval()
    N = len(idx)
    out = np.zeros((N, 128), dtype=np.float32)
    idx_t = torch.from_numpy(idx).to(store.device, dtype=torch.long)
    for start in range(0, N, batch_size):
        b_ids = idx_t[start : start + batch_size]
        nx, es, ed, ea, bv, B = store.collate_gpu(b_ids)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(nx, es, ed, ea, bv, B)
        out[start : start + B] = logits.float().cpu().numpy()
    return out


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.995) -> None:
    with torch.no_grad():
        for p_e, p in zip(ema_model.parameters(), model.parameters()):
            p_e.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for b_e, b in zip(ema_model.buffers(), model.buffers()):
            b_e.copy_(b)


def train_one_seed(
    seed: int,
    store: PackedGPUGraphStore,
    y_all: np.ndarray,
    train_idx: np.ndarray,
    valid_idx: np.ndarray,
    test_idx: np.ndarray,
    evaluator: Evaluator,
    epochs: int = 24,
    batch_size: int = 1024,
    emb_dim: int = 300,
    lr: float = 2.2e-3,
):
    ckpt_path = RESULTS_DIR / f"ckpt_gine_vn_s{seed}.npz"
    if ckpt_path.exists():
        d = np.load(ckpt_path)
        va_ap = eval_molpcba_ap(evaluator, y_all[valid_idx], d["val_logits"].astype(np.float32))
        te_ap = eval_molpcba_ap(evaluator, y_all[test_idx], d["test_logits"].astype(np.float32))
        print(f"[GINE+VN s={seed}] Loaded cached ckpt | Val AP={va_ap:.5f} | Test AP={te_ap:.5f}", flush=True)
        return va_ap, te_ap

    t0 = time.time()
    set_seed(seed)
    device = store.device
    model = MultiTaskGINEVirtualNode(emb_dim=emb_dim, num_layers=5, dropout=0.25, num_tasks=128).to(device)
    ema_model = copy.deepcopy(model).eval()

    # Keep train targets + observed mask on GPU (~350k x 128 x 4B = 179 MB x 2 = 358 MB)
    y_tr_np = y_all[train_idx]
    mask_tr_t = torch.from_numpy((~np.isnan(y_tr_np)).astype(np.float32)).to(device)
    y_tr_t = torch.from_numpy(np.nan_to_num(y_tr_np, nan=0.0).astype(np.float32)).to(device)
    tr_idx_t = torch.from_numpy(train_idx).to(device, dtype=torch.long)

    y_va_np = y_all[valid_idx]
    y_te_np = y_all[test_idx]

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    n_tr = len(train_idx)
    best_val_ap = -1.0
    best_val_logits = None
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        ep_loss = 0.0
        n_batches = 0
        for start in range(0, n_tr, batch_size):
            sl = perm[start : start + batch_size]
            b_ids = tr_idx_t[sl]
            yb = y_tr_t[sl]
            mb = mask_tr_t[sl]
            nx, es, ed, ea, bv, B = store.collate_gpu(b_ids)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(nx, es, ed, ea, bv, B)
                loss_mat = F.binary_cross_entropy_with_logits(logits, yb, reduction="none") * mb
                loss = loss_mat.sum() / mb.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            update_ema(ema_model, model, decay=0.992 if ep < 8 else 0.996)
            ep_loss += float(loss.item())
            n_batches += 1
        sched.step()

        if ep in {16, 20, 22, epochs} or ep == epochs:
            val_raw = predict_gnn(model, store, valid_idx, batch_size=1024)
            val_ema = predict_gnn(ema_model, store, valid_idx, batch_size=1024)
            ap_raw = eval_molpcba_ap(evaluator, y_va_np, val_raw)
            ap_ema = eval_molpcba_ap(evaluator, y_va_np, val_ema)
            cand_ap, cand_logits, cand_m = (ap_ema, val_ema, ema_model) if ap_ema >= ap_raw else (ap_raw, val_raw, model)
            if cand_ap > best_val_ap:
                best_val_ap = cand_ap
                best_val_logits = cand_logits.copy()
                best_state = {k: v.detach().cpu().clone() for k, v in cand_m.state_dict().items()}
            print(
                f"  [GINE+VN s={seed} ep={ep:02d}/{epochs}] loss={ep_loss/n_batches:.4f} "
                f"val_raw={ap_raw:.5f} val_ema={ap_ema:.5f} best_val={best_val_ap:.5f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    # Strictly evaluate locked test ONCE on best valid-selected weights
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    test_logits = predict_gnn(model, store, test_idx, batch_size=1024)
    test_ap = eval_molpcba_ap(evaluator, y_te_np, test_logits)

    np.savez(
        ckpt_path,
        val_logits=best_val_logits.astype(np.float16),
        test_logits=test_logits.astype(np.float16),
        val_ap=np.float64(best_val_ap),
        test_ap=np.float64(test_ap),
        seed=np.int64(seed),
    )
    print(f"[GINE+VN s={seed}] DONE in {time.time()-t0:.1f}s | Best Val AP={best_val_ap:.5f} | Locked Test AP={test_ap:.5f}", flush=True)
    del model, ema_model, best_state, y_tr_t, mask_tr_t
    torch.cuda.empty_cache()
    return best_val_ap, test_ap


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--emb_dim", type=int, default=300)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feat = np.load(DATA_DIR / "molpcba_features_cache.npz", allow_pickle=False)
    y_all = feat["y"]
    train_idx = feat["train_idx"]
    valid_idx = feat["valid_idx"]
    test_idx = feat["test_idx"]
    evaluator = Evaluator(name="ogbg-molpcba")
    store = PackedGPUGraphStore(DATA_DIR / "molpcba_graphs_packed.npz", device)

    val_aps, test_aps = [], []
    for s in args.seeds:
        va, te = train_one_seed(
            s, store, y_all, train_idx, valid_idx, test_idx, evaluator,
            epochs=args.epochs, batch_size=args.batch_size, emb_dim=args.emb_dim,
        )
        val_aps.append(va)
        test_aps.append(te)

    print(
        f"[GINE+VN SUMMARY] {len(args.seeds)} seeds: "
        f"Val AP = {np.mean(val_aps):.5f} +/- {np.std(val_aps):.5f} | "
        f"Test AP = {np.mean(test_aps):.5f} +/- {np.std(test_aps):.5f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
