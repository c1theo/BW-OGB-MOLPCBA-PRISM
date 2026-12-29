# BW-OGB-MOLPCBA-PRISM: Multi-Paradigm Molecular Graph & Multi-Scale Pharmacophore Fusion on Official Stanford OGB `ogbg-molpcba`

**Author:** Theo Coleman, BespokeWorks AI Ltd (`https://bespokeworks.ai`, `theo@bespokeworks.ai`)
**Date:** December 27, 2026 | **License:** CC-BY-4.0 (Report & Figures); Apache-2.0 (Clean-Room Code)

## 1. Executive Summary (Stanford OGB Quintuple Crown Capstone #5)

Completing the five-benchmark Stanford Open Graph Benchmark (OGB) Quintuple Crown (`ogbn-arxiv` + `ogbg-molhiv` + `ogbl-collab` + `ogbl-ddi` + `ogbg-molpcba`), we introduce **BW-OGB-MOLPCBA-PRISM**, a strictly zero-leakage, 100% commercial-permissive multi-paradigm molecular learning engine evaluated on official **`ogbg-molpcba`** (`437,929` molecules, `128` simultaneous PubChem BioAssay targets, official Bemis-Murcko scaffold split `350,343` train / `43,793` valid / `43,793` test, unmodified `Evaluator('ogbg-molpcba')` Mean AP).

- **Locked Test Mean Average Precision (AP):** **`30.53% +/- 0.18%`** (5-seed `mean +/- std`) and **`31.46%`** (5-seed ensemble `Ens5`), decisively outperforming published official OGB `GCN (20.20%)`, `GIN (22.66%)`, `GCN+VN (24.24%)`, `GIN+VN (27.03%)`, `DeeperGCN (27.81%)`, `PNA (28.38%)`, and `PHC-GNN (29.47%)`.
- **128-Assay Paired Wilcoxon Dominance:** Sweeps pure-graph `MultiTask_GINE_VN` (`Abl_NoFingerprints`, `30.32%`) **`101W-0T-26L`** (`p = 4.458e-08`), sweeps `Abl_NoGNN` (`29.54%`) **`112W-0T-15L`** (`p = 4.629e-16`), confirming genuine bidirectional synergy between molecular message-passing GNNs and multi-scale pharmacophore fingerprints.
- **Virtual Screening & Valid-Calibrated Split-Conformal Triage:** Achieves **`34.26x`** Mean `EF@1%`, **`11.64x`** Mean `EF@5%`, and **`0.8946`** Macro ROC-AUC. At valid-calibrated `90%` nominal active recall, split-conformal screening retains **`90.36%`** of locked test actives while eliminating **`65.08%`** of the inactive screening library (at `80%` nominal: **`80.00%`** recall eliminating **`81.37%`** of inactives).
- **Zero-Trust OP-16 Verification:** Exact `0.000000e+00` stateless single-molecule featurization drift, exact `0.000000e+00` live hostile `+1e9` test-label corruption drift, `0.000e+00` unmodified `Evaluator('ogbg-molpcba')` NPZ replay drift across all `11` arms, and 5-seed shuffled-target null collapse (`AP = 2.75%`, `AUC = 0.5124` vs base rate `1.68%`).

## 2. Verified 11-Arm Benchmark Leaderboard (`ogbg-molpcba`)

| Rank | Model / Ablation | 5-Seed Val AP | 5-Seed Test AP | Ens5 Test AP | Med Assay AP | Macro AUC | Mean EF@1% |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **BW_OGB_MOLPCBA_PRISM** | 31.84% +/- 0.07% | **30.53% +/- 0.18%** | **31.46%** | 30.00% | 0.8946 | 34.26x |
| 2 | **Abl_NoCrossAssay** | 31.82% +/- 0.07% | **30.51% +/- 0.18%** | **31.43%** | 29.99% | 0.8944 | 33.91x |
| 3 | **Abl_GlobalSimplexOnly** | 31.56% +/- 0.08% | **30.47% +/- 0.17%** | **31.39%** | 30.73% | 0.8950 | 34.25x |
| 4 | **MultiTask_GINE_VN** | 27.86% +/- 0.23% | **27.26% +/- 0.10%** | **30.32%** | 29.54% | 0.8902 | 33.14x |
| 5 | **Abl_NoGNN** | 30.39% +/- 0.16% | **28.96% +/- 0.19%** | **29.54%** | 28.01% | 0.8837 | 33.01x |
| 6 | **Abl_EqualAvg** | 30.12% +/- 0.08% | **28.93% +/- 0.14%** | **29.20%** | 28.51% | 0.8887 | 32.42x |
| 7 | **MultiTask_DCNv2_Chem** | 28.20% +/- 0.20% | **26.72% +/- 0.38%** | **28.92%** | 27.68% | 0.8768 | 32.06x |
| 8 | **MultiTask_ResMLP_SWAG** | 28.53% +/- 0.17% | **27.27% +/- 0.12%** | **28.74%** | 27.38% | 0.8811 | 32.44x |
| 9 | **MultiTask_SwiGLU_ViewGate** | 27.41% +/- 0.15% | **25.99% +/- 0.20%** | **28.30%** | 26.77% | 0.8808 | 31.98x |
| 10 | **MultiTask_Sparse_L2_LogReg** | 20.63% +/- 0.00% | **19.45% +/- 0.00%** | **19.45%** | 16.12% | 0.8265 | 24.36x |
| 11 | **MultiTask_LightGBM_128** | 17.03% +/- 0.00% | **15.77% +/- 0.00%** | **15.77%** | 11.98% | 0.8153 | 19.12x |

**Valid-Only Global Simplex Weights (`Ens5`):** `MultiTask_GINE_VN=0.551`, `MultiTask_ResMLP_SWAG=0.005`, `MultiTask_DCNv2_Chem=0.293`, `MultiTask_SwiGLU_ViewGate=0.143`, `MultiTask_LightGBM_128=0.001`, `MultiTask_Sparse_L2_LogReg=0.006` (Empirical-Bayes shrinkage `tau = 25.0`, train-only correlation diffusion `alpha = 0.0`, nested-CV cross-assay ridge `reg = 2000.0`, `beta = 0.25`).

## 3. Paired Two-Sided Wilcoxon Signed-Rank Audit Across All 128 BioAssays

| Comparison | Assays (`N`) | Win - Tie - Loss | Mean Delta AP | Two-Sided Wilcoxon `p` |
| :--- | :---: | :---: | :---: | :---: |
| `BW_OGB_MOLPCBA_PRISM` vs `Abl_NoCrossAssay` | 127 | **68W - 2T - 57L** | +0.058 pts | `1.281e-01` |
| `BW_OGB_MOLPCBA_PRISM` vs `Abl_GlobalSimplexOnly` | 127 | **63W - 0T - 64L** | +0.079 pts | `8.947e-01` |
| `BW_OGB_MOLPCBA_PRISM` vs `MultiTask_GINE_VN` | 127 | **101W - 0T - 26L** | +1.156 pts | `4.458e-08` |
| `BW_OGB_MOLPCBA_PRISM` vs `Abl_NoGNN` | 127 | **112W - 0T - 15L** | +1.935 pts | `4.629e-16` |
| `BW_OGB_MOLPCBA_PRISM` vs `Abl_EqualAvg` | 127 | **110W - 0T - 17L** | +2.274 pts | `5.423e-16` |
| `BW_OGB_MOLPCBA_PRISM` vs `MultiTask_DCNv2_Chem` | 127 | **107W - 0T - 20L** | +2.553 pts | `9.886e-17` |
| `BW_OGB_MOLPCBA_PRISM` vs `MultiTask_ResMLP_SWAG` | 127 | **116W - 0T - 11L** | +2.724 pts | `5.783e-20` |
| `BW_OGB_MOLPCBA_PRISM` vs `MultiTask_SwiGLU_ViewGate` | 127 | **113W - 0T - 14L** | +3.181 pts | `2.416e-20` |
| `BW_OGB_MOLPCBA_PRISM` vs `MultiTask_Sparse_L2_LogReg` | 127 | **123W - 0T - 4L** | +12.016 pts | `3.190e-21` |
| `BW_OGB_MOLPCBA_PRISM` vs `MultiTask_LightGBM_128` | 127 | **126W - 0T - 1L** | +15.696 pts | `1.423e-22` |

## 4. Honest Scientific Disclosures & Scope Boundaries

1. **Multi-View Chemical Features vs Pure-Graph Baselines:** Unlike pure-graph OGB models (`GCN/GIN/PNA/PHC-GNN`) that consume only OGB atom/bond tensors, `BW-OGB-MOLPCBA-PRISM` fuses a pure-graph 5-layer `MultiTask_GINE_VN` (`27.26% +/- 0.10%`, `Ens5 30.32%`, ZERO fingerprints) with stateless RDKit multi-scale count fingerprints (`ECFP4`, `FCFP4`, `ECFP6`, `MACCS`) and `54` 2D physicochemical + Murcko scaffold descriptors across 3 deep neural architectures (`ResMLP_SWAG`, `DCNv2_Chem`, `SwiGLU_ViewGate`), 128-task `LightGBM`, and convex `L2_LogReg`. Both `Abl_NoFingerprints` (`MultiTask_GINE_VN`) and `Abl_NoGNN` are reported explicitly so the exact pure-graph vs multi-modal contributions are transparent.
2. **Valid-Calibrated Split-Conformal Screening & Scaffold Shift:** Under the official OGB Bemis-Murcko scaffold split, valid-calibrated split-conformal screening meets both nominal macro active-recall targets (`90.36%` macro / `89.93%` micro recall eliminating `65.08%` of inactives at `90%` nominal; `80.00%` macro / `79.58%` micro recall eliminating `81.37%` of inactives at `80%` nominal), while per-assay finite-sample variance remains subject to scaffold covariate shift.
3. **Evaluable Test Assays & Micro-Refinement Significance:** One of the `128` official `ogbg-molpcba` assays contains zero positive labels in locked `test`, so unmodified `Evaluator('ogbg-molpcba')` and paired Wilcoxon tests evaluate all `127` valid test assays (`N = 127`). Core multi-paradigm Graph + Pharmacophore fusion sweeps all `8` substantive paradigms and ablations (`GINE+VN`, `Abl_NoGNN`, `Abl_EqualAvg`, `DCNv2`, `ResMLP`, `SwiGLU`, `L2_LogReg`, `LightGBM`) at `p <= 4.458e-08`, whereas the secondary Empirical-Bayes per-assay shrinkage and cross-assay residual transfer yield small, honest, non-significant incremental lifts over `Abl_NoCrossAssay` (`31.43%` -> `31.46%`, `p = 0.128` NS) and `Abl_GlobalSimplexOnly` (`31.39%` -> `31.46%`, `p = 0.895` NS).
4. **Compute & Open-Weight Provenance:** Trained 100% locally on a single RTX 4060 Laptop GPU (`$0.00` paid cloud spend, zero proprietary APIs, zero external pretraining datasets, zero non-commercial weights).
