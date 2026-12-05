# 後續優化路線圖（Future Plan）

- **制定日期**：2026-12-05（最近更新：2026-12-05）
- **目前最佳成績**：
  - 本地 `region_load_viewA`（分層 Q1 跨戶 5-Fold）Weighted MAE：**`1.57458`**（鎖定 P1 底座 `v2_nodoy_reg`，View C **`1.77832`**；含 `doy` 最佳為 `v3_q4_doy_reg` `1.56116`）
  - **Kaggle Leaderboard 推進軌跡**：
    1. `lightgbm_baseline.csv`（11 特徵、9 月驗證）：**`2.15367`**
    2. `lightgbm_hvac_all.csv`（18 特徵、全量 300 樹）：**`2.11229`**（`-0.04138`）
    3. `lightgbm_hvac_all_viewA_5fold.csv`（18 特徵、View A 5-Fold 300 樹）：**`2.10638`**（`-0.00591`）
    4. `lightgbm_hvac_all_viewA_5fold_es.csv`（18 特徵、View A 5-Fold ES）：**`2.10320`**（`-0.00318`）
    5. `lightgbm_all_v2_viewA_5fold_taes.csv`（63 特徵、View A 5-Fold Target-Aware ES）：**`1.93369`**（`-0.16951`）
    6. `lightgbm_all_v2_region_load_5fold_taes.csv`（P0 氣候區+負載分層 5-Fold CV）：**`1.91667`**（`-0.01702`）
    7. `lightgbm_v3_q4_doy_reg_region_load_5fold_taes.csv`（P0 FE v3 補缺+Q4畫像+正則化，含 `doy`）：**`1.90012`**（`-0.01655`）
    8. `lightgbm_v2_nodoy_reg_region_load_5fold_taes.csv`（P0 去 `dayofyear` + `col0.8/sub0.8`）：**`1.84887`**（**`-0.05125`**，累計 **`-0.30480`**）
    9. `lightgbm_v3_clim_q4_nodoy_reg_region_load_5fold_taes.csv`（P0 完整 FE v3 去 `doy`）：**`1.84985`**（留作 P3 多樣性候選）

---

## 本機運算與基準備忘

- **硬體環境**：
  - 工作站叢集 `ws1`–`ws6`（皆為 Dual Intel Xeon Platinum 8352V，144 logical CPUs / 755 GiB RAM，`@student nproc = 2048` threads），可透過 `ssh` + `rsync` 平行執行，每機單進程以 `OMP_NUM_THREADS=72 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 --n-jobs 72` 跑完整 5-Fold TAES 約 `7–9 分鐘`。
  - 原先本機開發機為 Apple M3（4 P-core + 4 E-core）。
- **提速預設**：所有數值特徵維持 `float32`、LightGBM 開啟 `force_col_wise=True`，`.venv/bin/python`（LightGBM 4.6.0 / Python 3.12.16）。
- **既有架構重點程式**：
  - [src/fe_v2_experiment.py](../src/fe_v2_experiment.py)（v2 特徵與 TAES 訓練）
  - [src/cv_stratified.py](../src/cv_stratified.py)（8 氣候區、`region_load_viewA` 分層 5-Fold、2D MDS 與氣象補缺）
  - [src/fe_v3_experiment.py](../src/fe_v3_experiment.py)（FE v3 消融與正則化多機 TAES）
  - [src/cv_eval.py](../src/cv_eval.py)（三視角驗證基礎模組）

---

## 分階段優化計畫（P0 → P4）

### ✅ P0｜CV 穩定化、氣象補缺與特徵精煉（已完成，LB `1.93369 → 1.84887`）

- [x] **升級「氣候區＋耗能強度分層」5-Fold Q1 OOD CV (`region_load_viewA`)**：5 折標準差由 `0.255` 降至 `0.172`，消除 `heating` `31` 樹早停崩潰，LB 實測由 `1.93369` 降至 **`1.91667`**。
- [x] **正則化與去偏 Q4 住戶畫像 (`colsample_bytree=0.8, subsample=0.8, subsample_freq=1`)**：修正預設 LightGBM 高方差分裂，View C 降至 `1.758–1.768`，`v3_q4_doy_reg` 將 View A 壓至 `1.56116`、LB 降至 **`1.90012`**。
- [x] **移除單調 `dayofyear`（`--no-doy`）決定性驗證**：確認訓練期 `dayofyear <= 273` 在 10–12 月測試期造成 `+0.33°F` 暖偏差，停用 `dayofyear` 的 `v2_nodoy_reg`（62 特徵）將 LB 大幅推低至 **`1.84887`**（`-0.05125`），鎖定作為 P1 統一底座；`v3_clim_q4_nodoy_reg`（`1.84985`，各折最穩且冷暖較準）留作 P3 多樣性融合候選。

---

### ✅ P1｜Two-Stage 目標間物理耦合串接（已完成，View A `1.57458 → 1.50558`）

- [x] **零洩漏 Stage 1 OOF + 雙視角嚴格驗證**（[P1 實驗紀錄](experiments/2026-12-05-p1-two-stage-oof.md)）：
  - 對比 `s1_group5`（整戶全期抽離 `2.72903`）與 `s1_calib`（Q1 跨戶 5-Fold `1.59955` ＋ Q2–Q3 LOMO `1.73110`，與全 200 戶皆見過訓練集之 Test Q4 一致）。
  - 在 `p1_calib_core_col07`（`core` 即時物理耦合＋`colsample=0.7`）下，**全 4 個目標在 `region_load_viewA` 與 View C 雙雙改善**：View A 由 `1.57458` 暴降至 **`1.50558`**（**`-0.06900`**，其中 `fan_energy` `-0.20498`、`heating` `-0.08196`、`cooling` `-0.05133`），View C 降至 **`1.77204`**（`-0.00628`）；已產出 `submissions/lightgbm_p1_all4_v2_nodoy_reg_5fold_taes.csv` 待測 LB。

---

### 🔄 P2｜對抗 Q4 低溫偏移與 `-17°F` 極端外推短板（待啟動）

- **問題**：Test Q4 均溫 `52.03°F`、最低溫 `-17°F`（Train 最低僅 `2°F`、且 70% 訓練樣本在暖季）；樹模型在超出訓練葉節點範圍時無法外推，會直接拉平暖氣預測。
- **兩條互補路線**：
  1. **氣候樣本權重（Density Ratio Importance Weighting）**：依 `P_test(Outdoor_Temp) / P_train(Outdoor_Temp)`（裁切至合理區間如 `[0.3, 3.0]`）加權訓練樣本，引導樹模型把分裂點多配置在 `20–55°F` 區間，觀察在 View A（冷季）與 View C（暖季）的權衡表現。
  2. **導入線性外推模型／殘差模型**：
     - 測試 LightGBM `linear_tree=True`（葉節點線性回歸可沿溫差外推）。
     - 測試 **1D-CNN / GRU 時序神經網路**（直接輸入過去 48 步 + 未來外生氣象/排程序列，L1 Loss 訓練），專攻樹模型在低溫外推與平滑時序慣性的弱點。

---

### P3｜跨家族多樣性融合與後處理驗證

- **檢查環境並納入異質模型**（依 [研究調查](research/2026-12-04-hvac-methods.md) 建議順序）：
  - **CatBoost**（`MAE` 損失，對類別特徵 `household_id` / `Schedule` 與高基數交互往往更穩）。
  - **XGBoost**（`reg:absoluteerror`）。
  - 連同優化後的 **LightGBM** 與 **P2 時序神經網路（GRU / 1D-CNN）**，在一致的 5-Fold OOF 上做非負加權融合（建議用 L1 最小化求最佳目標別權重）。
- **後處理消融（僅於 CV 驗證有效才套用）**：
  - 強制非負 `clip(lower=0)` 與物理上界截斷驗證（`fan <= 30`、`cool/heat <= 60`）。
  - 針對耗能目標極小值歸零門檻（soft/hard zero-thresholding，例如 `< τ` 歸 `0`）逐目標掃描對 MAE 的實際改善。

---

### P4｜收尾階段：跨家族 Teacher-Student / Curriculum Pseudo-Labeling

- **前置條件**：必須在 **P0–P3 完成後**才進行，確保 Teacher Ensemble 明顯強於單一模型，避免確認偏誤（Confirmation Bias）。
- **本地無洩漏驗證機制**：
  - 在 View A 每一折中，把該折驗證的約 13 戶 Q1 視為「無標籤資料」，僅以該折訓練集訓練 Teacher Ensemble 產出 Q1 偽標籤，再餵回 Student 訓練，檢驗該折 13 戶真實 Q1 MAE 是否**確實勝過 Teacher Ensemble 本身**。
- **實作策略（Curriculum + 不確定度加權）**：
  1. 以跨家族 Teacher（LightGBM + CatBoost + XGBoost + NN）預測 Test Q4，計算模型間標準差 `std` 作為不確定度指標。
  2. **由易到難兩階段（Curriculum）**：第一輪先選 `std` 最低的高信心子集（搭配 `sample_weight` 約 `0.2–0.3`）讓 134 戶缺冬季住戶建立初步 Q4 響應；第二輪再依不確定度反比權重擴大納入試樣並加強 Student 正則化（Noisy Student：`colsample_bytree=0.7`, `subsample=0.8`）。
  3. **只有當本地 View A 確認打敗 Teacher Ensemble 時**，才採用最終 Pseudo-Label 輸出提交。
