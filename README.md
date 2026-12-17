# NTU 115-1 ML Learning Tech Regression Game

Kaggle competition: [https://www.kaggle.com/competitions/ntu-115-1-ml-learning-tech-reg-game](https://www.kaggle.com/competitions/ntu-115-1-ml-learning-tech-reg-game)

> **Start Here**:
>
> - **Visual Modeling Trajectory & Takeaways (GitHub-native)**: [`REPORT.md`](REPORT.md) *(recommended 5-min read with embedded figures & links to code/logs)*
> - **Formal 7-page Technical Paper**: [`competition_note.pdf`](competition_note.pdf) ([LaTeX source](competition_note.tex))
> - **Final 21-Module Code Walkthrough**: [`docs/pipeline.md`](docs/pipeline.md) *(this `main` branch keeps the 21 modules used by the finalized pipeline; exploratory EDA, ablation, and probe scripts are preserved on `exp/hvac-dag-p2`)*

## Final Results

Evaluation metric: **Weighted MAE** $= 0.4 \cdot \text{MAE}(\text{indoor\_temperature}) + 0.2 \cdot \text{MAE}(\text{cooling\_energy}) + 0.2 \cdot \text{MAE}(\text{heating\_energy}) + 0.2 \cdot \text{MAE}(\text{fan\_energy})$.

| Submission                          | Description                                                                                                |         Public LB |                 Private LB |
| ----------------------------------- | ---------------------------------------------------------------------------------------------------------- | ----------------: | -------------------------: |
| `p4_zero_thr_kal_lam015_w100.csv` | **Final Selected (Primary)**: P4 ensemble + zero-threshold + indoor Kalman ($\lambda=0.15, w=1.0$) | **1.57172** | **1.59087 (Rank 5)** |
| `p4_zero_thr.csv`                 | **Final Selected (Backup)**: P4 ensemble + zero-threshold (default indoor $\lambda=0.35, w=0.5$)   |           1.58116 |                            |
| `p4_zero_thr_kal_lam010_w100.csv` | P4 ensemble + zero-threshold + indoor Kalman ($\lambda=0.10, w=1.0$)                                     |           1.57393 |                            |

*(Initial LightGBM baseline Public LB: `2.15367` → Final best Public LB: `1.57172`, Private LB: `1.59087`, Rank 5. See [`REPORT.md`](REPORT.md) for the full visual narrative and failed-idea log.)*

### Trajectory at a Glance

| Milestone                            |             Public LB | Key Change                                                                                                                                                                                          |
| ------------------------------------ | --------------------: | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Baseline LightGBM                    |           `2.15367` | Raw features, September split ([`src/baseline.py`](src/baseline.py))                                                                                                                               |
| FE v2 + TAES + 8-Region 5-Fold       |           `1.91667` | HVAC temp-gap features + stratified climate-region CV ([`src/cv_stratified.py`](src/cv_stratified.py))                                                                                             |
| Remove `dayofyear`                 |           `1.84887` | Dropped monotonic calendar index (`-0.05125` LB); kept `doy_cos` ([`src/fe_v3_experiment.py`](src/fe_v3_experiment.py))                                                                        |
| Stage 1–3 Physics DAG               |           `1.68806` | Causal `DAG-A` (`s1_fan` excluded), `linear_tree` cold tail, `fan_phys` residual ([`src/dag_p2_stage2.py`](src/dag_p2_stage2.py), [`src/dag_p2_stage3_fan.py`](src/dag_p2_stage3_fan.py)) |
| P2.5 Episode-Reset + Kalman          |           `1.61464` | 35 episode-reset features + closed-loop Kalman indoor rollout ([`src/p25_episode_trajectory.py`](src/p25_episode_trajectory.py))                                                                   |
| P3 Symmetry + EB + Kalman v2         |           `1.59451` | 76-col `nohh` heating + `EB_K150_tau40` halving Audit B (`-42% -> -21%`) ([`src/p3_kalman_symmetry_pseudo.py`](src/p3_kalman_symmetry_pseudo.py))                                            |
| P4 Cross-Family Ensemble             |           `1.58583` | LGBM + XGBoost + **SeqNet (1D-CNN + Bi-GRU, PyTorch)** ([`src/p4_ensemble.py`](src/p4_ensemble.py))                                                                                          |
| Post-Processing + Kalman $\lambda$ | **`1.57172`** | Zero-thresholding + indoor $\lambda=0.15, w=1.0$ ($\lambda=0.10$ → **Private `1.59087`, Rank 5**) ([`src/kalman_lambda.py`](src/kalman_lambda.py))                                    |

## Methodology Overview

1. **EDA & OOD Structure** ([`docs/dataset.md`](docs/dataset.md), [`communications/eda/eda_report.md`](communications/eda/eda_report.md)):
   - 200 households at 30-minute intervals (`train`: Jan–Sep, `test`: Q4 Oct–Dec).
   - 134/200 (67%) households joined after Q1 and have no winter training data; 24.3% of Test Q4 timestamps are colder than the household's training minimum.
2. **Multi-View Honest Validation** ([`src/cv_eval.py`](src/cv_eval.py), [`src/cv_stratified.py`](src/cv_stratified.py), [`src/es_policy.py`](src/es_policy.py)):
   - **View A**: 8-climate-region stratified 5-fold CV (all final main models are trained under this split).
   - **VA_SM**: Summer-masked 5-fold CV simulating the 89 Jun–Sep households without winter records.
   - **View C**: September temporal holdout, plus **Audit B** checking 30–50°F Test Q4 mean symmetry.
   - Inner-fold Target-Aware Early Stopping (`ES_MODE=inner`) and removal of monotonic `dayofyear` features (`-0.05125` Public LB).
3. **3-Stage Causal DAG & Physics-Informed Modeling**:
   - **Stage 1** ([`src/hvac_stage1_features.py`](src/hvac_stage1_features.py)): Exogenous thermal RC, solar, psychrometric, and degree-day features generating leak-free OOF proxies.
   - **Stage 2 & P2.5** ([`src/dag_p2_stage2.py`](src/dag_p2_stage2.py), [`src/p25_episode_trajectory.py`](src/p25_episode_trajectory.py)): Causal ordering (`indoor / cooling / heating -> fan`, strictly excluding `s1_fan` feedback), household-ID-free symmetric winter classifiers (`nohh`), Empirical Bayes shrinkage (`EB_K150_tau40`) for heating, `linear_tree + Huber` cold-tail extrapolation, and episode-reset trajectory features.
   - **Stage 3** ([`src/dag_p2_stage3_fan.py`](src/dag_p2_stage3_fan.py)): Equipment physics baseline (`fan_phys`) + cross-family residual models + bimodal boundary gates (`< 0.20 -> 0`, `>= 0.65 -> 30`) and `0.25`-min tick rounding.
4. **P3/P4 Cross-Family Ensemble & Post-Processing**:
   - **Cross-Family Ensemble** ([`src/p4_ensemble.py`](src/p4_ensemble.py), [`src/p4_gbdt_models.py`](src/p4_gbdt_models.py), [`src/p4_pytorch_seq.py`](src/p4_pytorch_seq.py)): Per-target blend of LightGBM, XGBoost, **SeqNet (1D-CNN + Bi-GRU, PyTorch)**, and **Kalman v2** state-space $\Delta T$ rollout for indoor temperature (CatBoost trained as comparison family).
   - **Post-Processing** ([`src/postprocess_zero.py`](src/postprocess_zero.py), [`src/kalman_lambda.py`](src/kalman_lambda.py)): L1 blend zero-thresholding (`cooling < 1.5`, `heating < 2.0`, `fan < 1.5` $\to 0$) and Kalman $\lambda$ / share tuning (`lam=0.15, kal_w=1.0`).

## Repository Structure

- [`competition_note.pdf`](competition_note.pdf) / [`competition_note.tex`](competition_note.tex): Final 7-page competition report.
- `src/`: 21 modular scripts for validation, feature engineering, 3-stage DAG training, ensembling, and post-processing.
- `communications/`: Detailed experiment logs, EDA reports, error analyses, and figures (indexed in [`communications/context.md`](communications/context.md)).
- `docs/`: Dataset schema ([`docs/dataset.md`](docs/dataset.md)) and end-to-end final pipeline guide ([`docs/pipeline.md`](docs/pipeline.md)).
- `results/`: Saved CV summaries, probe scores, and logs (large `.npz` prediction caches are git-ignored).
- `data/raw/` & `submissions/`: Competition CSVs and generated submissions (git-ignored).

## Setup & Usage

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download competition data into `data/raw/`:

```bash
kaggle competitions download -c ntu-115-1-ml-learning-tech-reg-game
unzip -n ntu-115-1-ml-learning-tech-reg-game.zip -d data/raw
```

Run the September-split baseline:

```bash
python src/baseline.py --iterations 300 --submit
```

Apply zero-threshold post-processing to a P4 ensemble submission:

```bash
python src/postprocess_zero.py \
  --sub submissions/p4_cross_family_ensemble_champion.csv \
  --out submissions/p4_zero_thr.csv
```
