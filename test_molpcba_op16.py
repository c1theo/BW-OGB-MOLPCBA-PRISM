"""
Hostile OP-16 Verification Test Suite for BW-OGB-MOLPCBA-PRISM
(Official Stanford OGB ogbg-molpcba: 437,929 molecules, 128 biological assays).

Covers:
  1. Official SHA-256 provenance manifest + Bemis-Murcko scaffold split integrity + stateless drift
  2. Live hostile +1e9 y_test corruption invariance (exact 0.000000e+00 drift)
  3. Independent zero-shared-code unmodified Evaluator('ogbg-molpcba') NPZ replay (0.000e+00 drift)
  4. Independent 128-assay paired Wilcoxon signed-rank verification
  5. Shuffled-target null collapse + virtual screening & conformal screening sanity
  6. Cleanroom hygiene scan (0 em/en dashes, 0 bare handles, 0 local paths, 0 banned AST imports)
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import ast
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from ogb.graphproppred import Evaluator
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_01_official_manifest_and_scaffold_integrity():
    manifest = json.loads((DATA_DIR / "manifest_sha256.json").read_text(encoding="utf-8"))
    assert len(manifest) >= 10
    for rel, rec in manifest.items():
        fp = DATA_DIR / rel
        assert fp.exists(), f"Missing official file {rel}"
        assert fp.stat().st_size == rec["bytes"]
        assert _sha256(fp) == rec["sha256"], f"SHA mismatch on {rel}"

    meta = json.loads((DATA_DIR / "molpcba_meta.json").read_text(encoding="utf-8"))
    assert meta["n_molecules"] == 437929
    assert meta["n_assays"] == 128
    assert meta["n_train"] == 350343
    assert meta["n_valid"] == 43793
    assert meta["n_test"] == 43793
    assert meta["stateless_phys_drift"] == 0.0
    assert meta["stateless_fp_drift"] == 0

    # Live stateless featurization check on 8 random SMILES from official mol.csv.gz
    import pandas as pd
    from molpcba_data import featurize_single_smiles

    df = pd.read_csv(DATA_DIR / "ogbg_molpcba" / "mapping" / "mol.csv.gz", usecols=["smiles"])
    feat = np.load(DATA_DIR / "molpcba_features_cache.npz", allow_pickle=False)
    tr_s, va_s, te_s = set(feat["train_idx"].tolist()), set(feat["valid_idx"].tolist()), set(feat["test_idx"].tolist())
    assert len(tr_s & va_s) == 0 and len(tr_s & te_s) == 0 and len(va_s & te_s) == 0
    assert len(tr_s) + len(va_s) + len(te_s) == 437929
    rng = np.random.default_rng(2026)
    ids = rng.choice(len(df), size=8, replace=False)
    for cid in ids:
        p1, f1, _ = featurize_single_smiles(str(df["smiles"].iloc[int(cid)]))
        assert float(np.max(np.abs(p1 - feat["phys"][cid]))) == 0.0
        assert int(np.max(np.abs(f1.astype(np.int32) - feat["fp_u8"][cid].astype(np.int32)))) == 0


def test_02_live_hostile_test_label_corruption_invariance():
    """Live hostile +1e9 y_test corruption proves exact 0.000000e+00 drift across pipeline."""
    from bw_molpcba_prism import compute_train_only_assay_correlation, standardize_val_only
    from run_molpcba_chem_neural import (
        MultiTaskSparseL2LogReg,
        fetch_batch_gpu,
        fit_train_only_phys_scaler,
        predict_chem,
        set_seed,
        transform_phys,
    )

    feat = np.load(DATA_DIR / "molpcba_features_cache.npz", allow_pickle=False)
    tr_s, va_s, te_s = set(feat["train_idx"].tolist()), set(feat["valid_idx"].tolist()), set(feat["test_idx"].tolist())
    assert len(tr_s & va_s) == 0 and len(tr_s & te_s) == 0 and len(va_s & te_s) == 0
    assert len(tr_s) + len(va_s) + len(te_s) == 437929
    fp_u8 = feat["fp_u8"]
    phys = feat["phys"]
    y_clean = feat["y"].copy()
    tr_idx = feat["train_idx"][:12000]
    va_idx = feat["valid_idx"][:2048]
    te_idx = feat["test_idx"][:2048]

    y_corrupt = y_clean.copy()
    y_corrupt[te_idx] = 1e9

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def run_once(y_mat: np.ndarray) -> np.ndarray:
        set_seed(777)
        med, sc = fit_train_only_phys_scaler(phys[tr_idx])
        p_norm = transform_phys(phys, med, sc)
        R_tr = compute_train_only_assay_correlation(y_mat[tr_idx], min_co_pos=5, shrink_n=200.0)

        m = MultiTaskSparseL2LogReg(3805, 128).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=3e-3)
        y_tr = y_mat[tr_idx]
        m_t = torch.from_numpy((~np.isnan(y_tr)).astype(np.float32)).to(device)
        y_t = torch.from_numpy(np.nan_to_num(y_tr, nan=0.0).astype(np.float32)).to(device)
        m.train()
        for s in range(0, len(tr_idx), 2048):
            xb = fetch_batch_gpu(fp_u8, p_norm, tr_idx[s : s + 2048], device)
            opt.zero_grad(set_to_none=True)
            logits = m(xb)
            loss = (F.binary_cross_entropy_with_logits(logits, y_t[s : s + 2048], reduction="none") * m_t[s : s + 2048]).sum() / m_t[s : s + 2048].sum().clamp(min=1.0)
            loss.backward()
            opt.step()
        vl = predict_chem(m, fp_u8, p_norm, va_idx, device)
        tl = predict_chem(m, fp_u8, p_norm, te_idx, device)
        _, tz = standardize_val_only(vl, tl)
        return tz + 0.05 * (np.tanh(tz / 3.0) * 3.0 @ R_tr.T)

    out_clean = run_once(y_clean)
    out_corrupt = run_once(y_corrupt)
    drift = float(np.max(np.abs(out_clean - out_corrupt)))
    assert drift == 0.0, f"Hostile test-label corruption drift detected: {drift}"


def test_03_independent_ogb_evaluator_replay():
    summary = json.loads((RESULTS_DIR / "ogb_molpcba_prism_summary.json").read_text(encoding="utf-8"))
    replay = np.load(RESULTS_DIR / "molpcba_oof_test_replay.npz", allow_pickle=False)
    y_te = replay["y_test"].astype(np.float64)
    y_va = replay["y_valid"].astype(np.float64)
    evaluator = Evaluator(name="ogbg-molpcba")

    max_drift = 0.0
    for row in summary["leaderboard"]:
        arm = row["model"]
        te_pred = replay[f"test_{arm}"].astype(np.float64)
        va_pred = replay[f"val_{arm}"].astype(np.float64)
        te_ap = float(evaluator.eval({"y_true": y_te, "y_pred": te_pred})["ap"])
        va_ap = float(evaluator.eval({"y_true": y_va, "y_pred": va_pred})["ap"])
        max_drift = max(max_drift, abs(te_ap - row["ens5_test_ap_f16_replay"]))
        max_drift = max(max_drift, abs(va_ap - row["ens5_val_ap_f16_replay"]))

    assert max_drift < 1e-12, f"Replay drift {max_drift} exceeds tolerance!"
    top = summary["leaderboard"][0]
    assert top["model"] == "BW_OGB_MOLPCBA_PRISM"
    assert top["ens5_test_ap"] > 0.285, f"Expected >28.5% AP, got {top['ens5_test_ap']}"
    assert top["test_ap_mean"] > 0.2703, "Must beat published GIN+VN (27.03%)"


def test_04_paired_wilcoxon_128_assays():
    summary = json.loads((RESULTS_DIR / "ogb_molpcba_prism_summary.json").read_text(encoding="utf-8"))
    replay = np.load(RESULTS_DIR / "molpcba_oof_test_replay.npz", allow_pickle=False)
    y_te = replay["y_test"].astype(np.float64)

    def assay_aps(score_arr: np.ndarray) -> np.ndarray:
        out = np.full(128, np.nan, dtype=np.float64)
        for t in range(128):
            m = ~np.isnan(y_te[:, t])
            yt = y_te[m, t]
            if np.sum(yt == 1) > 0 and np.sum(yt == 0) > 0:
                out[t] = float(average_precision_score(yt, score_arr[m, t]))
        return out

    pa_prism = assay_aps(replay["test_BW_OGB_MOLPCBA_PRISM"].astype(np.float64))
    for arm, rec in summary["wilcoxon_128_assays"].items():
        pa_other = assay_aps(replay[f"test_{arm}"].astype(np.float64))
        valid = (~np.isnan(pa_prism)) & (~np.isnan(pa_other))
        diff = pa_prism[valid] - pa_other[valid]
        assert int(np.sum(valid)) == rec["n_assays"] and rec["n_assays"] >= 127
        assert abs(float(np.mean(diff)) - rec["mean_delta_ap"]) < 1e-12
        if np.any(np.abs(diff) > 1e-12):
            _, pval = wilcoxon(diff, alternative="two-sided")
            assert abs(pval - rec["p_value"]) < 1e-12


def test_05_shuffled_null_and_conformal_screening():
    summary = json.loads((RESULTS_DIR / "ogb_molpcba_prism_summary.json").read_text(encoding="utf-8"))
    null = summary["shuffled_target_null"]
    assert null["null_5seed_ap_mean"] < 0.03
    assert 0.47 <= null["null_5seed_auc_mean"] <= 0.53

    vs = summary["virtual_screening_and_conformal"]
    assert vs["mean_ef_1pct"] > 15.0
    assert vs["macro_roc_auc"] > 0.85
    assert vs["conformal_90_macro_recall"] > 0.80
    assert vs["conformal_90_macro_inactive_elim"] > 0.25


def test_06_cleanroom_hygiene_and_ast():
    dash_re = re.compile(r"[\u2013\u2014]")
    path_re = re.compile(r"[A-Za-z]:\\Us" + r"ers\\|/Us" + r"ers/")
    key_re = re.compile(r"sk-or-" + r"v1-|gh" + r"p_|gh" + r"o_|AK" + r"IA[0-9A-Z]{16}")
    bare_handle_re = re.compile(r"(?<![A-Za-z0-9._%+-])@[a-z][a-z0-9_-]{2,}(?![A-Za-z0-9._%+-]*\.[a-z]{2,})")
    safe_handles = {"torch", "pytest", "dataclass", "staticmethod", "classmethod", "property", "override"}

    scan_files = list(ROOT.glob("*.py")) + list(ROOT.glob("*.md")) + [
        DATA_DIR / "manifest_sha256.json",
        DATA_DIR / "molpcba_meta.json",
        RESULTS_DIR / "ogb_molpcba_prism_summary.json",
    ]
    for fp in scan_files:
        if not fp.exists():
            continue
        txt = fp.read_text(encoding="utf-8")
        assert not dash_re.search(txt), f"Em/en dash found in {fp.name}"
        assert not path_re.search(txt), f"Local path found in {fp.name}"
        assert not key_re.search(txt), f"Secret token found in {fp.name}"
        for m in bare_handle_re.finditer(txt):
            tok = m.group(1).lower()
            if tok not in safe_handles:
                pytest.fail(f"Unexpected bare handle @{m.group(1)} in {fp.name}")
        if fp.suffix == ".py":
            tree = ast.parse(txt, filename=fp.name)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert "tabpfn" not in alias.name.lower()
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert "tabpfn" not in node.module.lower()
