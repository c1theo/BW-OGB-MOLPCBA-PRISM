"""
Orthogonal Non-Neural 128-Task Gradient-Boosted Decision Trees (MultiTask_LightGBM_128)
on Official Stanford OGB ogbg-molpcba (437,929 molecules, 128 biological assays).

Zero-Leakage & Windows-Safe Design:
  - Strictly train-fit 64-dim Randomized SVD on log1p(multi-scale fingerprints) computed once
    in main process (zero top-level torch import so ProcessPoolExecutor workers stay <80 MB RAM!).
  - Concatenates [Phys_54 | MACCS_167 | TrainFit_SVD_64] = 285 dense float32 features saved
    to temporary memory-mapped .npy files shared read-only across 10 worker processes.
  - Each worker sets OMP/OPENBLAS/MKL=1 and runs LightGBM(n_jobs=1, force_col_wise=True)
    with early stopping strictly on valid_idx (ZERO test labels touched).
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR = RESULTS_DIR / "_tmp_gbdt_mmap"


def compute_train_only_svd_gpu(fp_u8: np.ndarray, train_idx: np.ndarray, n_components: int = 64, seed: int = 42) -> np.ndarray:
    """2-step Halko-Martinsson-Tropp SVD on GPU fit STRICTLY on train_idx ONLY."""
    import torch

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    N, D = fp_u8.shape
    k = n_components
    r = k + 16
    rng = torch.Generator(device=device)
    rng.manual_seed(seed)
    omega = torch.randn((D, r), generator=rng, device=device, dtype=torch.float32)

    mean_acc = torch.zeros(D, device=device, dtype=torch.float64)
    bs = 8192
    for s in range(0, len(train_idx), bs):
        b = torch.from_numpy(fp_u8[train_idx[s : s + bs]]).to(device).float()
        mean_acc += torch.log1p(b).double().sum(dim=0)
    mu = (mean_acc / float(len(train_idx))).float()

    G = torch.zeros((D, r), device=device, dtype=torch.float32)
    for s in range(0, len(train_idx), bs):
        b = torch.log1p(torch.from_numpy(fp_u8[train_idx[s : s + bs]]).to(device).float()) - mu
        G += b.T @ (b @ omega)
    Q, _ = torch.linalg.qr(G)

    G2 = torch.zeros((D, r), device=device, dtype=torch.float32)
    for s in range(0, len(train_idx), bs):
        b = torch.log1p(torch.from_numpy(fp_u8[train_idx[s : s + bs]]).to(device).float()) - mu
        G2 += b.T @ (b @ Q)
    Q2, _ = torch.linalg.qr(G2)

    C = torch.zeros((r, r), device=device, dtype=torch.float64)
    for s in range(0, len(train_idx), bs):
        b = torch.log1p(torch.from_numpy(fp_u8[train_idx[s : s + bs]]).to(device).float()) - mu
        proj = (b @ Q2).double()
        C += proj.T @ proj
    eigvals, eigvecs = torch.linalg.eigh(C)
    order = torch.argsort(eigvals, descending=True)[:k]
    V_k = (Q2.double() @ eigvecs[:, order]).float()

    Z_all = np.zeros((N, k), dtype=np.float32)
    for s in range(0, N, bs):
        e = min(N, s + bs)
        b = torch.log1p(torch.from_numpy(fp_u8[s:e]).to(device).float()) - mu
        Z_all[s:e] = (b @ V_k).cpu().numpy()

    del omega, mean_acc, mu, G, Q, G2, Q2, C, eigvals, eigvecs, V_k
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[Train-Only GPU SVD] {N:,} x {D} -> {k} dims in {time.time()-t0:.1f}s", flush=True)
    return Z_all


def fit_train_only_phys(phys: np.ndarray, train_idx: np.ndarray) -> np.ndarray:
    pt = phys[train_idx]
    med = np.median(pt, axis=0).astype(np.float32)
    iqr = (np.percentile(pt, 75, axis=0) - np.percentile(pt, 25, axis=0)).astype(np.float32)
    std = np.std(pt, axis=0).astype(np.float32)
    scale = np.where(iqr > 1e-6, iqr, np.where(std > 1e-6, std, 1.0)).astype(np.float32)
    return np.arcsinh((phys - med) / scale).astype(np.float32)


def _train_assay_worker(args_tuple: Tuple[int, str, int, int]) -> Tuple[int, np.ndarray, np.ndarray]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import lightgbm as lgb

    t, tmp_dir_str, seed, n_estimators = args_tuple
    td = Path(tmp_dir_str)
    X_tr = np.load(td / "X_tr.npy", mmap_mode="r")
    X_va = np.load(td / "X_va.npy", mmap_mode="r")
    X_te = np.load(td / "X_te.npy", mmap_mode="r")
    y_tr_t = np.load(td / "y_tr.npy", mmap_mode="r")[:, t]
    y_va_t = np.load(td / "y_va.npy", mmap_mode="r")[:, t]

    m_tr = ~np.isnan(y_tr_t)
    m_va = ~np.isnan(y_va_t)
    yt_tr = np.array(y_tr_t[m_tr], dtype=np.float32)
    yt_va = np.array(y_va_t[m_va], dtype=np.float32)

    val_pred = np.zeros(X_va.shape[0], dtype=np.float32)
    test_pred = np.zeros(X_te.shape[0], dtype=np.float32)
    if np.sum(yt_tr == 1) < 2 or np.sum(yt_tr == 0) < 2:
        return t, val_pred, test_pred

    # Cap observed rows cleanly for fast exact LightGBM training while keeping 100% of positives!
    idx_obs = np.flatnonzero(m_tr)
    if len(idx_obs) > 120000:
        pos_idx = idx_obs[yt_tr == 1]
        neg_idx = idx_obs[yt_tr == 0]
        rng = np.random.default_rng(seed + t)
        max_neg = max(100000, 20 * len(pos_idx))
        if len(neg_idx) > max_neg:
            neg_idx = rng.choice(neg_idx, size=max_neg, replace=False)
        keep = np.sort(np.concatenate([pos_idx, neg_idx]))
        X_fit = np.array(X_tr[keep], dtype=np.float32)
        y_fit = np.array(y_tr_t[keep], dtype=np.float32)
    else:
        X_fit = np.array(X_tr[idx_obs], dtype=np.float32)
        y_fit = yt_tr

    model = lgb.LGBMClassifier(
        n_estimators=n_estimators,
        learning_rate=0.06,
        num_leaves=31,
        max_depth=6,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_lambda=2.0,
        reg_alpha=0.5,
        n_jobs=1,
        force_col_wise=True,
        random_state=seed + t,
        verbose=-1,
    )
    if np.sum(yt_va == 1) > 0 and np.sum(yt_va == 0) > 0:
        model.fit(
            X_fit,
            y_fit,
            eval_set=[(np.array(X_va[m_va], dtype=np.float32), yt_va)],
            eval_metric="average_precision",
            callbacks=[lgb.early_stopping(25, verbose=False)],
        )
    else:
        model.fit(X_fit, y_fit)

    val_pred = model.predict(X_va, raw_score=True).astype(np.float32)
    test_pred = model.predict(X_te, raw_score=True).astype(np.float32)
    return t, val_pred, test_pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--svd_dim", type=int, default=64)
    parser.add_argument("--n_estimators", type=int, default=220)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    from ogb.graphproppred import Evaluator
    from molpcba_data import eval_molpcba_ap

    ckpt_path = RESULTS_DIR / f"ckpt_lgb_128_s{args.seed}.npz"
    feat = np.load(DATA_DIR / "molpcba_features_cache.npz", allow_pickle=False)
    fp_u8 = feat["fp_u8"]
    phys = feat["phys"]
    y_all = feat["y"]
    train_idx = feat["train_idx"]
    valid_idx = feat["valid_idx"]
    test_idx = feat["test_idx"]
    evaluator = Evaluator(name="ogbg-molpcba")

    if ckpt_path.exists():
        d = np.load(ckpt_path)
        va_ap = eval_molpcba_ap(evaluator, y_all[valid_idx], d["val_logits"].astype(np.float32))
        te_ap = eval_molpcba_ap(evaluator, y_all[test_idx], d["test_logits"].astype(np.float32))
        print(f"[LGB_128 s={args.seed}] Loaded cached ckpt | Val AP={va_ap:.5f} | Test AP={te_ap:.5f}", flush=True)
        return

    t0 = time.time()
    phys_norm = fit_train_only_phys(phys, train_idx)
    svd_all = compute_train_only_svd_gpu(fp_u8, train_idx, n_components=args.svd_dim, seed=args.seed)
    maccs_all = fp_u8[:, 3584:3751].astype(np.float32)
    X_all = np.concatenate([phys_norm, maccs_all, svd_all], axis=1).astype(np.float32)  # (437929, 285)

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    np.save(TMP_DIR / "X_tr.npy", X_all[train_idx])
    np.save(TMP_DIR / "X_va.npy", X_all[valid_idx])
    np.save(TMP_DIR / "X_te.npy", X_all[test_idx])
    np.save(TMP_DIR / "y_tr.npy", y_all[train_idx])
    np.save(TMP_DIR / "y_va.npy", y_all[valid_idx])
    del X_all, phys_norm, svd_all, maccs_all

    val_logits = np.zeros((len(valid_idx), 128), dtype=np.float32)
    test_logits = np.zeros((len(test_idx), 128), dtype=np.float32)

    tasks = [(t, str(TMP_DIR), args.seed, args.n_estimators) for t in range(128)]
    print(f"[LGB_128] Training 128 LightGBM models across {args.workers} workers (n_jobs=1, force_col_wise=True)...", flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for t, vp, tp in ex.map(_train_assay_worker, tasks):
            val_logits[:, t] = vp
            test_logits[:, t] = tp
            done += 1
            if done % 16 == 0 or done == 128:
                print(f"  [LGB_128] Completed {done}/128 assays ({time.time()-t0:.1f}s)...", flush=True)

    import shutil
    shutil.rmtree(TMP_DIR, ignore_errors=True)

    va_ap = eval_molpcba_ap(evaluator, y_all[valid_idx], val_logits)
    te_ap = eval_molpcba_ap(evaluator, y_all[test_idx], test_logits)
    np.savez(
        ckpt_path,
        val_logits=val_logits.astype(np.float16),
        test_logits=test_logits.astype(np.float16),
        val_ap=np.float64(va_ap),
        test_ap=np.float64(te_ap),
        seed=np.int64(args.seed),
    )
    print(f"[LGB_128 s={args.seed}] DONE in {time.time()-t0:.1f}s | Val AP={va_ap:.5f} | Locked Test AP={te_ap:.5f}", flush=True)


if __name__ == "__main__":
    main()
