"""
Official Stanford OGB ogbg-molpcba (437,929 molecules, 128 biological assays,
official Bemis-Murcko scaffold split 350,343 / 43,793 / 43,793) loader,
SHA-256 provenance manifest generator, packed GPU graph store builder,
and 100% stateless multi-scale molecular featurizer.

Zero-Leakage Guarantee:
  - Featurization is 100% per-molecule stateless (exact 0.000000e+00 single-row vs batch drift).
  - Official Bemis-Murcko scaffold split and unmodified Evaluator('ogbg-molpcba') Mean AP.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import builtins
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, GraphDescriptors, Lipinski, MACCSkeys, QED, rdMolDescriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Verbatim published official Stanford OGB ogbg-molpcba leaderboard references (Mean AP)
PUBLISHED_MOLPCBA_REFS = {
    "GCN (OGB Official)": {"test_ap": 0.2020, "test_std": 0.0024, "val_ap": 0.2059},
    "GIN (OGB Official)": {"test_ap": 0.2266, "test_std": 0.0028, "val_ap": 0.2305},
    "GCN + Virtual Node (OGB Official)": {"test_ap": 0.2424, "test_std": 0.0034, "val_ap": 0.2495},
    "GIN + Virtual Node (OGB Official)": {"test_ap": 0.2703, "test_std": 0.0023, "val_ap": 0.2798},
    "DeeperGCN (Li et al., 2020)": {"test_ap": 0.2781, "test_std": 0.0038, "val_ap": 0.2920},
    "PNA (Corso et al., NeurIPS20)": {"test_ap": 0.2838, "test_std": 0.0035, "val_ap": 0.2943},
    "PHC-GNN (Le et al., 2021)": {"test_ap": 0.2947, "test_std": 0.0026, "val_ap": 0.3068},
    "GIN + VN + Flag (Kong et al., CVPR22)": {"test_ap": 0.2834, "test_std": 0.0038, "val_ap": 0.2912},
}

# Fast, high-signal, numerically stable 2D physicochemical descriptors (zero slow 3D/Ipc calls)
_FAST_DESC_FUNCS = [
    ("MolWt", Descriptors.MolWt),
    ("ExactMolWt", Descriptors.ExactMolWt),
    ("HeavyAtomMolWt", Descriptors.HeavyAtomMolWt),
    ("MolLogP", Crippen.MolLogP),
    ("MolMR", Crippen.MolMR),
    ("TPSA", rdMolDescriptors.CalcTPSA),
    ("LabuteASA", rdMolDescriptors.CalcLabuteASA),
    ("HeavyAtomCount", Lipinski.HeavyAtomCount),
    ("NumValenceElectrons", Descriptors.NumValenceElectrons),
    ("NumHDonors", Lipinski.NumHDonors),
    ("NumHAcceptors", Lipinski.NumHAcceptors),
    ("NHOHCount", Lipinski.NHOHCount),
    ("NOCount", Lipinski.NOCount),
    ("NumRotatableBonds", Lipinski.NumRotatableBonds),
    ("NumHeteroatoms", Lipinski.NumHeteroatoms),
    ("RingCount", Lipinski.RingCount),
    ("NumAromaticRings", Lipinski.NumAromaticRings),
    ("NumAliphaticRings", Lipinski.NumAliphaticRings),
    ("NumSaturatedRings", Lipinski.NumSaturatedRings),
    ("NumAromaticHeterocycles", Lipinski.NumAromaticHeterocycles),
    ("NumAromaticCarbocycles", Lipinski.NumAromaticCarbocycles),
    ("NumAliphaticHeterocycles", Lipinski.NumAliphaticHeterocycles),
    ("NumAliphaticCarbocycles", Lipinski.NumAliphaticCarbocycles),
    ("NumSaturatedHeterocycles", Lipinski.NumSaturatedHeterocycles),
    ("NumSaturatedCarbocycles", Lipinski.NumSaturatedCarbocycles),
    ("FractionCSP3", Lipinski.FractionCSP3),
    ("NumBridgeheadAtoms", rdMolDescriptors.CalcNumBridgeheadAtoms),
    ("NumSpiroAtoms", rdMolDescriptors.CalcNumSpiroAtoms),
    ("NumAmideBonds", rdMolDescriptors.CalcNumAmideBonds),
    ("NumAtomStereoCenters", rdMolDescriptors.CalcNumAtomStereoCenters),
    ("BertzCT", GraphDescriptors.BertzCT),
    ("BalabanJ", GraphDescriptors.BalabanJ),
    ("HallKierAlpha", GraphDescriptors.HallKierAlpha),
    ("Kappa1", GraphDescriptors.Kappa1),
    ("Kappa2", GraphDescriptors.Kappa2),
    ("Kappa3", GraphDescriptors.Kappa3),
    ("Chi0", GraphDescriptors.Chi0),
    ("Chi1", GraphDescriptors.Chi1),
    ("Chi0v", GraphDescriptors.Chi0v),
    ("Chi1v", GraphDescriptors.Chi1v),
    ("Chi2v", GraphDescriptors.Chi2v),
    ("Chi3v", GraphDescriptors.Chi3v),
    ("Chi4v", GraphDescriptors.Chi4v),
    ("Chi0n", GraphDescriptors.Chi0n),
    ("Chi1n", GraphDescriptors.Chi1n),
    ("Chi2n", GraphDescriptors.Chi2n),
    ("QED", QED.qed),
    ("FormalCharge", Chem.GetFormalCharge),
]
N_PHYS_FEATURES = len(_FAST_DESC_FUNCS) + 6  # +6 Murcko scaffold topological ratios = 54
N_FP_FEATURES = 2048 + 1024 + 512 + 167  # 3751 (ECFP4_2048 + FCFP4_1024 + ECFP6_512 + MACCS_167)

# Lazily initialized per-process RDKit generators
_GENS = None


def _get_gens():
    global _GENS
    if _GENS is None:
        _GENS = (
            rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048),
            rdFingerprintGenerator.GetMorganGenerator(
                radius=2,
                fpSize=1024,
                atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen(),
            ),
            rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=512),
        )
    return _GENS


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_ogbg_molpcba_raw(data_dir: Path = DATA_DIR):
    """Load official ogbg-molpcba dataset, SMILES table, canonical scaffold splits, and Evaluator."""
    import torch
    from ogb.graphproppred import Evaluator, GraphPropPredDataset

    orig_input = builtins.input
    orig_load = torch.load
    builtins.input = lambda *a, **kw: "n"
    torch.load = lambda *a, **kw: orig_load(*a, **{**kw, "weights_only": False})
    try:
        ds = GraphPropPredDataset(name="ogbg-molpcba", root=str(data_dir))
    finally:
        builtins.input = orig_input
        torch.load = orig_load

    split_idx = ds.get_idx_split()
    mol_csv = data_dir / "ogbg_molpcba" / "mapping" / "mol.csv.gz"
    df = pd.read_csv(mol_csv)
    smiles = df["smiles"].astype(str).tolist()
    y_ds = np.asarray(ds.labels, dtype=np.float32)
    assert len(smiles) == len(ds) == 437929, f"Unexpected size {len(smiles)}"
    assert y_ds.shape == (437929, 128), f"Unexpected y shape {y_ds.shape}"
    assert len(split_idx["train"]) == 350343
    assert len(split_idx["valid"]) == 43793
    assert len(split_idx["test"]) == 43793

    # Verify exact label alignment against mapping/mol.csv.gz
    assay_cols = [c for c in df.columns if c not in {"mol_id", "smiles"}]
    assert len(assay_cols) == 128
    y_csv = df[assay_cols].to_numpy(dtype=np.float32)
    nan_match = np.array_equal(np.isnan(y_csv), np.isnan(y_ds))
    val_match = np.array_equal(np.nan_to_num(y_csv, nan=-1.0), np.nan_to_num(y_ds, nan=-1.0))
    assert nan_match and val_match, "SMILES CSV label mismatch vs OGB dataset!"

    evaluator = Evaluator(name="ogbg-molpcba")
    return ds, smiles, y_ds, assay_cols, split_idx, evaluator


def eval_molpcba_ap(evaluator, y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Official unmodified Stanford OGB Evaluator('ogbg-molpcba') Mean AP."""
    res = evaluator.eval({
        "y_true": np.asarray(y_true, dtype=np.float64),
        "y_pred": np.asarray(y_score, dtype=np.float64),
    })
    return float(res["ap"])


def per_assay_ap(y_true: np.ndarray, y_score: np.ndarray) -> np.ndarray:
    """Exact per-assay Average Precision matching OGB Evaluator('ogbg-molpcba')."""
    from sklearn.metrics import average_precision_score

    T = y_true.shape[1]
    aps = np.full(T, np.nan, dtype=np.float64)
    for t in range(T):
        mask = ~np.isnan(y_true[:, t])
        yt = y_true[mask, t]
        if np.sum(yt == 1) > 0 and np.sum(yt == 0) > 0:
            aps[t] = float(average_precision_score(yt, y_score[mask, t]))
    return aps


def featurize_single_smiles(smi: str) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    100% stateless single-molecule featurizer (exact 0.000000e+00 single-row vs batch drift).
    Returns:
      phys : (54,) float32 fast RDKit 2D physicochemical + Murcko scaffold ratios
      fp   : (3751,) uint8 [ECFP4_count_2048 | FCFP4_count_1024 | ECFP6_count_512 | MACCS_167]
      scaf : canonical Bemis-Murcko scaffold SMILES string
    """
    phys = np.zeros(N_PHYS_FEATURES, dtype=np.float32)
    fp = np.zeros(N_FP_FEATURES, dtype=np.uint8)
    scaf_smi = ""

    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return phys, fp, scaf_smi

    n_desc = len(_FAST_DESC_FUNCS)
    for i, (_, fn) in enumerate(_FAST_DESC_FUNCS):
        try:
            v = float(fn(mol))
            if not np.isfinite(v):
                v = 0.0
            elif v > 1e6:
                v = 1e6
            elif v < -1e6:
                v = -1e6
            phys[i] = v
        except Exception:
            phys[i] = 0.0

    # Murcko scaffold topological ratios
    n_heavy = max(mol.GetNumHeavyAtoms(), 1)
    n_rings = mol.GetRingInfo().NumRings()
    try:
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        scaf_smi = Chem.MolToSmiles(scaf, isomericSmiles=False) if scaf is not None else ""
        n_scaf_atoms = scaf.GetNumHeavyAtoms() if scaf is not None else 0
        n_scaf_rings = scaf.GetRingInfo().NumRings() if scaf is not None else 0
    except Exception:
        n_scaf_atoms, n_scaf_rings = 0, 0

    phys[n_desc + 0] = float(n_scaf_atoms) / float(n_heavy)
    phys[n_desc + 1] = float(n_heavy - n_scaf_atoms) / float(n_heavy)
    phys[n_desc + 2] = float(n_scaf_atoms)
    phys[n_desc + 3] = float(n_heavy - n_scaf_atoms)
    phys[n_desc + 4] = float(n_scaf_rings)
    phys[n_desc + 5] = float(n_rings - n_scaf_rings)

    m2, f2, m3 = _get_gens()
    c_m2 = np.clip(m2.GetCountFingerprintAsNumPy(mol), 0, 255).astype(np.uint8)
    c_f2 = np.clip(f2.GetCountFingerprintAsNumPy(mol), 0, 255).astype(np.uint8)
    c_m3 = np.clip(m3.GetCountFingerprintAsNumPy(mol), 0, 255).astype(np.uint8)
    mk = MACCSkeys.GenMACCSKeys(mol)
    c_maccs = np.frombuffer(mk.ToBitString().encode("ascii"), dtype=np.uint8) - ord("0")

    fp[0:2048] = c_m2
    fp[2048:3072] = c_f2
    fp[3072:3584] = c_m3
    fp[3584:3751] = c_maccs
    return phys, fp, scaf_smi


def _featurize_chunk(chunk_smiles: List[str]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    n = len(chunk_smiles)
    phys = np.zeros((n, N_PHYS_FEATURES), dtype=np.float32)
    fp = np.zeros((n, N_FP_FEATURES), dtype=np.uint8)
    scafs = [""] * n
    for i, s in enumerate(chunk_smiles):
        p, f, sc = featurize_single_smiles(s)
        phys[i] = p
        fp[i] = f
        scafs[i] = sc
    return phys, fp, scafs


def build_or_load_all_caches(data_dir: Path = DATA_DIR, n_workers: int = 12):
    """Build or load manifest, packed GPU graphs, and multi-scale molecular features."""
    feat_path = data_dir / "molpcba_features_cache.npz"
    graph_path = data_dir / "molpcba_graphs_packed.npz"
    manifest_path = data_dir / "manifest_sha256.json"
    meta_path = data_dir / "molpcba_meta.json"

    if feat_path.exists() and graph_path.exists() and manifest_path.exists() and meta_path.exists():
        print("[Cache] All ogbg-molpcba caches already exist on disk.", flush=True)
        return

    t0 = time.time()
    print("[OGB] Loading official Stanford OGB ogbg-molpcba (437,929 molecules, 128 assays)...", flush=True)
    ds, smiles, y_ds, assay_cols, split_idx, _ = load_ogbg_molpcba_raw(data_dir)
    print(f"[OGB] Loaded & label-verified in {time.time()-t0:.1f}s", flush=True)

    # 1. Pin SHA-256 of official raw files
    raw_root = data_dir / "ogbg_molpcba"
    manifest = {}
    for p in sorted(raw_root.rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(data_dir)).replace("\\", "/")
            manifest[rel] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Manifest] Pinned {len(manifest)} official OGB files -> {manifest_path.name}", flush=True)

    # 2. Pack all 437,929 graphs into flat contiguous GPU-ready arrays
    if not graph_path.exists():
        tg = time.time()
        N = len(ds)
        node_ptr = np.zeros(N + 1, dtype=np.int64)
        edge_ptr = np.zeros(N + 1, dtype=np.int64)
        xs, srcs, dsts, eas = [], [], [], []
        max_n = 0
        for i in range(N):
            g, _ = ds[i]
            nf = np.asarray(g["node_feat"], dtype=np.int16)
            ei = np.asarray(g["edge_index"], dtype=np.int16)
            ef = np.asarray(g["edge_feat"], dtype=np.uint8)
            nn_i = nf.shape[0]
            if nn_i > max_n:
                max_n = nn_i
            node_ptr[i + 1] = node_ptr[i] + nn_i
            edge_ptr[i + 1] = edge_ptr[i] + ei.shape[1]
            xs.append(nf)
            if ei.shape[1] > 0:
                srcs.append(ei[0])
                dsts.append(ei[1])
                eas.append(ef)
        assert max_n < 32767, f"max_n={max_n} overflows int16!"
        node_x = np.concatenate(xs, axis=0)
        edge_src = np.concatenate(srcs, axis=0)
        edge_dst = np.concatenate(dsts, axis=0)
        edge_attr = np.concatenate(eas, axis=0)
        np.savez(
            graph_path,
            node_x=node_x,
            edge_src=edge_src,
            edge_dst=edge_dst,
            edge_attr=edge_attr,
            node_ptr=node_ptr,
            edge_ptr=edge_ptr,
        )
        print(
            f"[Graphs] Packed {N:,} graphs ({node_x.shape[0]:,} atoms, {edge_src.shape[0]:,} dir edges, max_n={max_n}) "
            f"-> {graph_path.name} ({graph_path.stat().st_size/1e6:.1f} MB) in {time.time()-tg:.1f}s",
            flush=True,
        )

    # 3. Parallel 100% stateless multi-scale molecular featurization
    if not feat_path.exists():
        tf = time.time()
        N = len(smiles)
        chunk_size = 4096
        chunks = [smiles[i : i + chunk_size] for i in range(0, N, chunk_size)]
        phys_all = np.zeros((N, N_PHYS_FEATURES), dtype=np.float32)
        fp_all = np.zeros((N, N_FP_FEATURES), dtype=np.uint8)
        scafs_all: List[str] = []

        print(f"[Featurize] Running {len(chunks)} chunks across {n_workers} workers...", flush=True)
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            offset = 0
            for idx, (p_c, f_c, s_c) in enumerate(ex.map(_featurize_chunk, chunks)):
                m = p_c.shape[0]
                phys_all[offset : offset + m] = p_c
                fp_all[offset : offset + m] = f_c
                scafs_all.extend(s_c)
                offset += m
                if (idx + 1) % 20 == 0 or (idx + 1) == len(chunks):
                    print(f"  Featurized {offset:,}/{N:,} ({time.time()-tf:.1f}s)...", flush=True)

        # Save uncompressed npz for fast mmap / <1.5s load across training scripts!
        np.savez(
            feat_path,
            phys=phys_all,
            fp_u8=fp_all,
            y=y_ds,
            train_idx=np.asarray(split_idx["train"], dtype=np.int64),
            valid_idx=np.asarray(split_idx["valid"], dtype=np.int64),
            test_idx=np.asarray(split_idx["test"], dtype=np.int64),
        )
        # Verify exact single-row vs batch invariance on 20 random molecules
        rng = np.random.default_rng(42)
        check_ids = rng.choice(N, size=20, replace=False)
        max_phys_drift = 0.0
        max_fp_drift = 0
        for cid in check_ids:
            p1, f1, _ = featurize_single_smiles(smiles[int(cid)])
            max_phys_drift = max(max_phys_drift, float(np.max(np.abs(p1 - phys_all[cid]))))
            max_fp_drift = max(max_fp_drift, int(np.max(np.abs(f1.astype(np.int32) - fp_all[cid].astype(np.int32)))))
        assert max_phys_drift == 0.0 and max_fp_drift == 0, f"Stateless drift! {max_phys_drift}, {max_fp_drift}"

        # Save metadata summary
        tr_idx = np.asarray(split_idx["train"], dtype=np.int64)
        va_idx = np.asarray(split_idx["valid"], dtype=np.int64)
        te_idx = np.asarray(split_idx["test"], dtype=np.int64)
        tr_scaf = set(scafs_all[i] for i in tr_idx if scafs_all[i])
        va_scaf = set(scafs_all[i] for i in va_idx if scafs_all[i])
        te_scaf = set(scafs_all[i] for i in te_idx if scafs_all[i])
        meta = {
            "dataset": "ogbg-molpcba",
            "n_molecules": N,
            "n_assays": 128,
            "assay_names": assay_cols,
            "n_train": int(len(tr_idx)),
            "n_valid": int(len(va_idx)),
            "n_test": int(len(te_idx)),
            "n_phys_features": N_PHYS_FEATURES,
            "phys_feature_names": [nm for nm, _ in _FAST_DESC_FUNCS] + [
                "ScafAtomRatio", "SideChainAtomRatio", "ScafHeavyAtoms",
                "SideChainHeavyAtoms", "ScafRings", "NonScafRings",
            ],
            "n_fp_features": N_FP_FEATURES,
            "fp_slices": {"ecfp4": [0, 2048], "fcfp4": [2048, 3072], "ecfp6": [3072, 3584], "maccs": [3584, 3751]},
            "train_observed_fraction": float(np.mean(~np.isnan(y_ds[tr_idx]))),
            "train_positive_rate_observed": float(np.nanmean(y_ds[tr_idx])),
            "valid_positive_rate_observed": float(np.nanmean(y_ds[va_idx])),
            "test_positive_rate_observed": float(np.nanmean(y_ds[te_idx])),
            "train_test_scaffold_overlap": int(len(tr_scaf & te_scaf)),
            "train_valid_scaffold_overlap": int(len(tr_scaf & va_scaf)),
            "stateless_phys_drift": max_phys_drift,
            "stateless_fp_drift": max_fp_drift,
            "featurize_seconds": round(time.time() - tf, 2),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(
            f"[Featurize] Done in {time.time()-tf:.1f}s -> {feat_path.name} ({feat_path.stat().st_size/1e6:.1f} MB) "
            f"| scaffold train/test overlap={meta['train_test_scaffold_overlap']} | stateless drift=0.0",
            flush=True,
        )


if __name__ == "__main__":
    build_or_load_all_caches()
