# Final Submission Pipeline Guide

This document maps the exact code path on `main` that produces the final competition submissions:

- **Primary Selected Submission**: `submissions/p4_zero_thr_kal_lam015_w100.csv` (Public LB **`1.57172`**)
- **Backup Selected Submission**: `submissions/p4_zero_thr.csv` (Public LB **`1.58116`**)
- **Best Private LB Submission**: `submissions/p4_zero_thr_kal_lam010_w100.csv` (Public LB `1.57393`, Private LB **`1.59087`**, **Rank 5**)

> **Note**: Exploratory EDA, ablation, probe, and re-evaluation scripts are preserved on branch `exp/hvac-dag-p2`. The `main` branch keeps only the 21 modules required by the final submission pipeline.

---

## End-to-End Pipeline Flow

```text
data/raw/{train,test}.csv
  │
  ▼  1. Validation Splits & Feature Foundations
  │     src/baseline.py, src/cv_eval.py, src/cv_stratified.py, src/es_policy.py
  │     src/fe_v2_experiment.py, src/hvac_stage1_features.py
  │
  ▼  2. Stage 1 & Stage 2 (DAG-A: indoor -> cooling / heating)
  │     src/dag_p2_stage2.py
  │
  ▼  3. Stage 3 (Downstream fan_energy physics residual + gates)
  │     src/dag_p2_stage3_fan.py
  │
  ▼  4. P2.5 Episode-Reset Trajectory & Closed-Loop Indoor Rollout
  │     src/p25_episode_trajectory.py
  │
  ▼  5. P3 Kalman v2, Cold-Season Symmetry & Empirical Bayes Heating
  │     src/p3_kalman_symmetry_pseudo.py
  │
  ▼  6. P4 Cross-Family Models & Meta-Ensemble
  │     src/p4_features.py
  │     ├── src/p4_gbdt_models.py   (XGBoost + CatBoost)
  │     ├── src/p4_pytorch_seq.py   (Dilated 1D-CNN + Bi-GRU)
  │     └── src/p4_ensemble.py      (Per-target blend + Kalman v2)
  │           └──► submissions/p4_cross_family_ensemble_champion.csv (Public 1.58583)
  │
  ▼  7. Post-Processing (Final Submissions)
        ├── src/postprocess_zero.py ──► submissions/p4_zero_thr.csv (Public 1.58116)
        └── src/kalman_lambda.py    ──► p4_zero_thr_kal_lam015_w100.csv (Public 1.57172)
                                    ──► p4_zero_thr_kal_lam010_w100.csv (Private 1.59087, Rank 5)
```

---

## Module Reference (21 Files in `src/`)

### 1. Core Foundations & Validation
- [`src/baseline.py`](../src/baseline.py): Constants (`ROOT`, `TARGETS`, `WEIGHTS`), data loading, and September-split baseline.
- [`src/cv_eval.py`](../src/cv_eval.py): Multi-view CV split builders (View A, View B, View C) and Weighted MAE evaluator.
- [`src/cv_stratified.py`](../src/cv_stratified.py): 8-climate-region clustering and stratified 5-fold View A splits.
- [`src/compare_viewa_splits.py`](../src/compare_viewa_splits.py): Target-Aware Early Stopping (`TAES_CFG`) configuration and split utilities.
- [`src/es_policy.py`](../src/es_policy.py): Early-stopping policy (`val` vs `inner` holdout refit) shared by Stage 2–P3.

### 2. Feature Engineering & Stage 1–3 DAG
- [`src/hvac_features_experiment.py`](../src/hvac_features_experiment.py), [`src/fe_v2_experiment.py`](../src/fe_v2_experiment.py), [`src/fe_v3_experiment.py`](../src/fe_v3_experiment.py): Base HVAC lag, deadband, setpoint-step, and climate-space feature builders.
- [`src/hvac_stage1_features.py`](../src/hvac_stage1_features.py): Stage 1 exogenous physical feature groups (thermal RC, solar radiation, psychrometrics, degree-days).
- [`src/stage1_ablation.py`](../src/stage1_ablation.py), [`src/p1_two_stage.py`](../src/p1_two_stage.py): Shared Stage 1/P1 helper routines imported by downstream stages.
- [`src/dag_p2_stage2.py`](../src/dag_p2_stage2.py): Stage 1 calibrated OOF + Stage 2 DAG-A (`indoor`, `cooling`, `heating`), `nohh` symmetric winter classifiers, and `linear_tree + Huber` cold-tail extrapolation.
- [`src/dag_p2_stage3_fan.py`](../src/dag_p2_stage3_fan.py): Stage 3 `fan_energy` deterministic equipment physics (`fan_phys`) + residual GBDT + bimodal (`>0`, `>=29.5`) boundary gates.

### 3. P2.5 & P3 Trajectory / Symmetry Refinement
- [`src/p25_episode_trajectory.py`](../src/p25_episode_trajectory.py): Episode/cycle-reset features (`hard_ep_reset`) and 32-step closed-loop rollout for indoor temperature.
- [`src/p3_kalman_symmetry_pseudo.py`](../src/p3_kalman_symmetry_pseudo.py): `VA_SM` summer-masked 5-fold evaluation, 76-column `nohh` symmetric heating + Empirical Bayes shrinkage (`EB_K150_tau40`), `p3_mix50_roll` fan, and Kalman v2 indoor rollout. (Final P3 champion uses `--ignore-pseudo`.)

### 4. P4 Cross-Family Ensemble
- [`src/p4_features.py`](../src/p4_features.py): Shared leak-free tabular & sequence feature builders (`load_p4_context`).
- [`src/p4_gbdt_models.py`](../src/p4_gbdt_models.py): Trains XGBoost and CatBoost models across `VA`, `VA_SM`, `VC`, and `Test Q4`.
- [`src/p4_pytorch_seq.py`](../src/p4_pytorch_seq.py): Symmetrized multi-target Dilated 1D-CNN + Bi-GRU sequence model (PyTorch CPU).
- [`src/p4_ensemble.py`](../src/p4_ensemble.py): Per-target cross-family meta-ensemble + re-anchored Kalman v2 (`CachedKalmanV2Runner`), outputting `submissions/p4_cross_family_ensemble_champion.csv`.

### 5. Final Post-Processing
- [`src/postprocess_zero.py`](../src/postprocess_zero.py): Applies zero-thresholds (`cooling < 1.5`, `heating < 2.0`, `fan < 1.5` $\to 0$) to `p4_cross_family_ensemble_champion.csv`, producing `submissions/p4_zero_thr.csv` (Public `1.58116`).
- [`src/kalman_lambda.py`](../src/kalman_lambda.py): Sweeps indoor Kalman anchor weight $\lambda \in \{0.35, 0.25, 0.20, 0.15, 0.10\}$ and Kalman share $w \in \{0.5, 0.75, 1.0\}$ using cached Kalman v2 boosters. Replacing the indoor column of `p4_zero_thr.csv` produces:
  - `p4_zero_thr_kal_lam015_w100.csv` (Public **`1.57172`**)
  - `p4_zero_thr_kal_lam010_w100.csv` (Public `1.57393`, Private **`1.59087`**, **Rank 5**)
