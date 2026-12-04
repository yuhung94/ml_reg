# 後續優化路線圖（Future Plan）

- **制定日期**：2026-12-05
- **目前最佳成績**：
  - 本地 View A (`q1_group_ood`) Weighted MAE：**`1.58102`**（`indoor=0.91227, cool=0.57223, heat=2.34433, fan=3.16398`）
  - 本地 View C (`sep_forward`) Weighted MAE：**`1.81426`**（`indoor=0.95278, cool=3.10207, heat=0.08644, fan=3.97724`）
  - **Kaggle Leaderboard 推進軌跡**：
    1. `lightgbm_baseline.csv`（11 特徵、9 月驗證）：**`2.15367`**
    2. `lightgbm_hvac_all.csv`（18 特徵、全量 300 樹）：**`2.11229`**（`-0.04138`）
    3. `lightgbm_hvac_all_viewA_5fold.csv`（18 特徵、View A 5-Fold 300 樹）：**`2.10638`**（`-0.00591`）
    4. `lightgbm_hvac_all_viewA_5fold_es.csv`（18 特徵、View A 5-Fold ES）：**`2.10320`**（`-0.00318`）
    5. `lightgbm_all_v2_viewA_5fold_taes.csv`（63 特徵、View A 5-Fold Target-Aware ES）：**`1.93369`**（**`-0.16951`**，累計 **`-0.21998`**）

---

## 本機運算與基準備忘

- **硬體環境**：Apple M3（4 P-core + 4 E-core）。
- **提速預設**：所有數值特徵維持 `float32`、LightGBM 開啟 `force_col_wise=True`、`n_jobs=4`–`6`（避免過度調度到慢速 E-core），消融快篩時可先固定參數比對同基準，確定後再跑完整 5-Fold Target-Aware ES。
- **既有架構重點程式**：
  - [src/fe_v2_experiment.py](../src/fe_v2_experiment.py)（目前最強特徵管線與 TAES 訓練）
  - [src/eda_household_regions.py](../src/eda_household_regions.py)（200 戶相似矩陣、8 氣候區與 2D MDS 嵌入）
  - [src/cv_eval.py](../src/cv_eval.py)（三視角驗證基礎模組）

---

## 分階段優化計畫（P0 → P4）

### P0｜CV 穩定化、氣象補缺與特徵精煉（最高優先、最快見效）

1. **升級「氣候區＋耗能強度分層」5-Fold Q1 OOD CV**
   - **問題**：原 View A 5 折僅依 `(q1_rows, household_id)` 輪詢，造成 Fold 0 (`1.244`, 風扇均值 2.86, 暖氣 1.59) 與 Fold 4 (`2.010`, 風扇均值 11.48) 難度落差太大，也使 `heating_energy` Early Stopping 步數震盪（`31`–`766` 樹）。
   - **做法**：依 [eda_household_regions.py](../src/eda_household_regions.py) 找出的 **8 個氣候區 (`region_id`)** 與各戶 Q1 平均暖氣/風扇強度做**分層 Group 5-Fold**；另可測試在各折內加入「溫和過渡季（如 4 月或 9 月部分樣本）」作為 Early Stopping 監控，避免單一冷季驗證再次把 `cooling_energy` 截斷。
2. **鄰居氣象補缺 + 氣候空間特徵（FE v3）**
   - **鄰居修補室外缺值**：用 `test.csv` 定義的 `corr >= 0.98` 最近鄰（已驗證 9 月重建 MAE `1.175°F`），優先填補 `train` 活性期 `1,057` 筆與 `test` 活性期 `720` 筆（93.3% 可修補）之 `Outdoor_Temperature` / `Outdoor_Humidity` 缺值，確保所有滾動特徵零斷裂。
   - **加入氣候座標與同區基準**：納入 `region_id`（`R1`–`R8`）、2D MDS 氣候座標 `(mds_1, mds_2)`，幫助缺 Q1 的 134 戶更穩健共享同區鄰居的冬季行為。
   - **特徵精簡與 `dayofyear` 對照驗證**：
     - 測試 **`all_v2` 拔除 `Group 3 (household_profile)`**（因 `plus_hh_prof` 單獨加入曾讓 View A 從 `1.6629` 退步至 `1.6940`）。
     - 在已納入 `doy_cos` 與 `72h` 熱慣性的前提下，實測 `all_v2_no_doy` 的 TAES 提交表現（LB 對照），最終確認移除單調 `dayofyear` 是否對 Q4 11–12 月更安全。

---

### P1｜Two-Stage 目標間物理耦合串接

- **動機**：EDA 顯示 `cooling_energy` 與 `fan_energy` Pearson 相關高達 **`0.7103`**，冷暖氣任一開啟時風扇 **99.56%** 必轉，且佔權重 40% 的 `indoor_temperature` 直接反映 HVAC 是否介入。
- **做法**：
  - **Stage 1**：使用 5-Fold OOF（嚴禁使用真實 target lag 造成測試期不對稱）產生訓練期 OOF 與測試期預測的 `oof_indoor_temp`、`oof_cooling`、`oof_heating`（以及衍生的預測開關強度/與目標溫差 `oof_indoor - CoolSetpoint`）。
  - **Stage 2**：將上述 Stage 1 預測特徵（及其短時滾動統計）餵給 `fan_energy` 模型（並雙向測試是否也能微幅修正其他目標）。
  - **檢驗原則**：必須在 View A 與 View C 同時確認對 `fan_energy` MAE 與整體 Weighted MAE 有實質下降才保留。

---

### P2｜對抗 Q4 低溫偏移與 `-17°F` 極端外推短板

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
