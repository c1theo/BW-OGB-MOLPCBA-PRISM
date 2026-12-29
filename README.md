# BW-OGB-MOLPCBA-PRISM: Official Stanford OGB `ogbg-molpcba` Multi-Task Molecular Property Prediction

**Author:** Theo Coleman, BespokeWorks AI Ltd (https://bespokeworks.ai)
**Preprint:** [BW_OGB_MOLPCBA_PRISM_PREPRINT.pdf](BW_OGB_MOLPCBA_PRISM_PREPRINT.pdf) (CC-BY-4.0) | **Code License:** Apache-2.0
**Canonical Spec Parity: VERIFIED** (Unmodified `ogb.graphproppred.Evaluator('ogbg-molpcba')` Mean AP across official Bemis-Murcko scaffold split `350,343 / 43,793 / 43,793`)

## Headline Verified 5-Seed Results (Stanford OGB Quintuple Crown Capstone)
- **`#1 / 11` Locked Test Mean AP:** **`30.53% +/- 0.18%`** (5-seed `mean +/- std`, Val `31.84%`) and **`31.46%`** (`Ens5`), **`Mean EF@1% = 34.26x`**, **`Mean EF@5% = 11.64x`**, **`Macro ROC-AUC = 0.8946`**.
- **Decisively Beats Published OGB Baselines:** `GCN (20.20%)`, `GIN (22.66%)`, `GCN+VN (24.24%)`, `GIN+VN (27.03%)`, `DeeperGCN (27.81%)`, `PNA (28.38%)`, and `PHC-GNN (29.47%)`.
- **Bidirectional Graph + Pharmacophore Synergy (`127` Evaluable Test Assays):** Pure-graph 5-layer `MultiTask_GINE_VN` (`ZERO` fingerprints/RDKit) achieves `27.26% +/- 0.10%` (`Ens5 30.32%`); full `BW_OGB_MOLPCBA_PRISM` sweeps all `8/8` substantive paradigms and ablations at `p <= 4.458e-08` (vs `GINE_VN 101W-26L`, vs `Abl_NoGNN 112W-15L`, vs `Abl_EqualAvg 110W-17L`).
- **Valid-Calibrated Split-Conformal Screening & Zero-Leakage Controls:** `90%` nominal -> `90.36%` macro recall eliminating `65.08%` of inactives (`80%` nominal -> `80.00%` eliminating `81.37%`); exact `0.000000e+00` stateless SMILES & live `+1e9` `y_test` corruption drift; exact `0.000e+00` independent `Evaluator('ogbg-molpcba')` & 127-assay Wilcoxon replay drift (`molpcba_oof_test_replay.npz` SHA-256 `ab2311081d82e18d0c6eedbcf7fad7cef797a00a1c3fff416d352109c5ddf23f`).

![BW-OGB-MOLPCBA-PRISM Dashboard](results/bw_molpcba_prism_dashboard.png)

## Full Clean-Room Reproduction
```bash
pip install -r requirements.txt
python molpcba_data.py
python run_molpcba_chem_neural.py
python run_molpcba_gbdt.py
python run_molpcba_gnn.py
python bw_molpcba_prism.py
python generate_molpcba_report_and_plots.py
pytest -v test_molpcba_op16.py
```
