# 特徵工程 v2 消融與 Target-Aware Early Stopping 實驗

- **日期**：2026-12-04
- **狀態**：完成
- **程式**：[src/fe_v2_experiment.py](../../src/fe_v2_experiment.py)
- **產出提交檔**：`submissions/lightgbm_all_v2_viewA_5fold_taes.csv`（`70,106,668 bytes`）

---

## 1. 目的

1. 在統一的多視角驗證（View A `q1_group_ood` 跨戶冷季 OOD + View C `sep_forward` 9 月前向對照）上，對三組純外生新物理特徵（長熱慣性與可外推季節／當地太陽時、多步 Setpoint 動態與外生 Lead、跨戶住戶畫像）進行逐組消融，並檢驗是否能在補上長熱慣性與 `doy_cos` 後安全移除單調 `dayofyear`。
2. 修正先前 Early Stopping 在 View A 讓 `cooling_energy` 過早停在 `25.2` 棵樹的問題，實作 **Target-Aware Early Stopping**（`cooling_energy` 固定 `400` 棵樹，其餘 3 目標 `max_iter=2000, early_stopping=50`），生成 `all_v2` 的 View A 5-Fold 集成提交檔。

---

## 2. 資料與前處理

- **資料來源**：`data/raw/train.csv`（`1,315,200` 筆，200 戶）與 `data/raw/test.csv`（`883,200` 筆，200 戶）。
- **切分定義**：沿用 `src/cv_eval.py` 的 `build_splits(train)`（View A 5-Fold Q1 跨戶 OOD 與 View C 9 月驗證），評分採各目標非缺失驗證列 MAE 及官方權重（0.4 / 0.2 / 0.2 / 0.2）。
- **防洩漏與分段規則**：先合併 `train + test` 依 `(household_id, timestamp)` 排序，凡相鄰時間差不等於 30 分鐘即切分新 `segment`，所有 lag / rolling / lead 僅在同一連續段內計算；**未使用任何目標標籤（`indoor_temperature`、`*_energy`）作為特徵**。
- **速度優化（僅於 `submit` 階段啟用）**：將 `category` 以外的所有數值特徵轉為 `float32` 並設定 `force_col_wise=True`。

---

## 3. 新增特徵組（共 45 個新特徵，疊加於 `hvac_all` 18 特徵上＝63 維）

### 3.1 Group 1 (`inertia_season`，22 個特徵)
- **長時尺度室外溫統計**：`Outdoor_Temperature` 過去 `6h (12步)`、`12h (24步)`、`24h (48步)`、`72h (144步)` 滾動平均，以及 `24h` 滾動 `std` / `min` / `max`（`min_periods=1`）。
- **長時尺度溫差統計**：`cool_delta` 與 `heat_delta` 各自過去 `6h (12步)`、`12h (24步)`、`24h (48步)` 滾動平均。
- **室外溫短中期變化**：`outdoor_diff_1h`（減去 `t-2`）與 `outdoor_diff_3h`（減去 `t-6`）。
- **可外推週期與當地太陽時相位**：`doy_cos = cos(2π * dayofyear / 365.25)`、`hour_sin`、`hour_cos`；依每戶在合併資料各 UTC 整點平均 `Outdoor_Temperature` 最高小時求得 `hh_peak_utc_hour`，衍生 `local_solar_hour = (hour - hh_peak_utc_hour + 14.0) % 24.0` 及其 `local_solar_sin`、`local_solar_cos`。

### 3.2 Group 2 (`setpoint_dynamics`，14 個特徵；含外生 Lead)
- **多步 Setpoint 累計變動**：`Indoor_CoolSetpoint` 與 `Indoor_HeatSetpoint` 過去 `1h (2步)`、`2h (4步)`、`4h (8步)` 差值（`cool_sp_chg_{1h,2h,4h}`、`heat_sp_chg_{1h,2h,4h}`）。
- **切換事件記憶**：`schedule_changed`（`Schedule(t) != Schedule(t-1)` 且皆非空）與 `steps_since_sp_change`（同連續段內距離上次任一 Setpoint 變動之步數，上限 clip 至 `48`）。
- **外生前看 Lead（顯式註明使用未來外生特徵）**：同一連續段內之 `cool_sp_lead_1` (`t+1 - t`)、`heat_sp_lead_1`、`cool_sp_lead_2` (`t+2 - t`)、`heat_sp_lead_2`、`outdoor_lead_2` (`Outdoor(t+2) - Outdoor(t)`)、`outdoor_lead_4` (`Outdoor(t+4) - Outdoor(t)`)。此設計假設測試期可讀取整段已知的未來排程與預報室外氣象。

### 3.3 Group 3 (`household_profile`，9 個特徵)
- 依 `household_id` 在合併純外生資料彙總：`hh_cool_sp_mean`、`hh_heat_sp_mean`、`hh_deadband_med`、`hh_cool_sp_std`、`hh_heat_sp_std`、`hh_outdoor_mean`。
- 相對偏移：`cool_sp_rel_hh`、`heat_sp_rel_hh`、`outdoor_rel_hh`。

---

## 4. 模型、超參數與執行指令

- **模型**：各目標獨立 `lightgbm.LGBMRegressor`，`objective='regression_l1'`、`learning_rate=0.05`、`num_leaves=31`、`random_state=42`、`verbosity=-1`，其餘未設定參數沿用 LightGBM 4.6.0 預設；耗能預測截斷至 `>= 0`。
- **兩階段設定與執行指令**：
  1. **消融實驗**（固定 `n_estimators=300`, `float64`, `n_jobs=8`）：
     ```bash
     ~/myenv/bin/python src/fe_v2_experiment.py --mode ablate
     ```
     總耗時：`36m18s`（特徵建置 `9.1s`；5 組變體分別費時 `370.0s`、`317.5s`、`347.7s`、`574.5s`、`554.9s`）。
  2. **Target-Aware ES 與提交檔**（`float32`, `force_col_wise=True`, `n_jobs=6`）：
     - `indoor_temperature`、`heating_energy`、`fan_energy`：`max_iter=2000`, `early_stopping=50`
     - `cooling_energy`：固定 `n_estimators=400`（不經 Q1 驗證集提早停止）
     ```bash
     ~/myenv/bin/python src/fe_v2_experiment.py --mode submit --variant all_v2 --n-jobs 6
     ```
     總耗時：`25m16s`。
- **環境**：macOS Apple M3（4 P-core + 4 E-core），`~/myenv/bin/python`（LightGBM 4.6.0、pandas 2.2.3、NumPy 2.1.3）。

---

## 5. 實驗結果

### 5.1 五組特徵消融結果（固定 300 棵樹）

| 特徵變體 | 特徵數 | 驗證視角 | 室溫 MAE (0.4) | 冷氣 MAE (0.2) | 暖氣 MAE (0.2) | 風扇 MAE (0.2) | **加權 MAE** |
| --- | :---: | --- | ---: | ---: | ---: | ---: | ---: |
| *對照：`hvac_all`* | 18 | View A (`q1_group_ood`) | 1.09325 | 0.59338 | 2.43934 | **3.09530** | 1.66290 |
| `plus_inertia` | 40 | View A (`q1_group_ood`) | 0.99535 | 0.57669 | 2.41887 | 3.12279 | **1.62181** |
| `plus_sp_dyn` | 32 | View A (`q1_group_ood`) | 1.08609 | 0.59616 | **2.36963** | 3.20924 | 1.66944 |
| `plus_hh_prof` | 27 | View A (`q1_group_ood`) | 1.07115 | 0.59616 | 2.48600 | 3.24553 | 1.69400 |
| **`all_v2`** | 63 | **View A (`q1_group_ood`)** | 0.96884 | **0.56674** | 2.37380 | 3.17070 | **1.60978** |
| `all_v2_no_doy` | 62 | View A (`q1_group_ood`) | **0.96548** | 0.57541 | 2.37409 | 3.31656 | 1.63940 |
| *對照：`hvac_all`* | 18 | View C (`sep_forward`) | 1.12093 | 3.25575 | **0.08807** | 4.07528 | 1.93219 |
| `plus_inertia` | 40 | View C (`sep_forward`) | 1.01624 | 3.22955 | 0.08853 | 4.01472 | 1.87306 |
| `plus_sp_dyn` | 32 | View C (`sep_forward`) | 1.11363 | 3.14861 | 0.08860 | 3.99595 | 1.89209 |
| `plus_hh_prof` | 27 | View C (`sep_forward`) | 1.12007 | 3.21673 | 0.08792 | 4.03875 | 1.91671 |
| **`all_v2`** | 63 | **View C (`sep_forward`)** | **1.01192** | **3.12471** | 0.08864 | **3.97387** | **1.84221** |
| `all_v2_no_doy` | 62 | View C (`sep_forward`) | 1.04358 | 3.13259 | 0.09056 | 3.98192 | 1.85844 |

消融判讀：
- **`plus_inertia` 貢獻最大**：View A 降 `-0.04109`、View C 降 `-0.05913`，單靠這組室溫就跌破 `1.0`（`0.99535`）。
- **`plus_sp_dyn` 互補極強**：在 View C 大幅壓低製冷 MAE（`3.25575 → 3.14861`）與風扇 MAE（`4.07528 → 3.99595`），在 View A 壓低暖氣 MAE（`2.43934 → 2.36963`）；與 `plus_inertia` + `plus_hh_prof` 結合為 `all_v2` 時產生協同效應，View A 進一步降至 **`1.60978`**、View C 降至 **`1.84221`**。
- **`plus_hh_prof` 單獨加入有跨戶過擬合風險**：單用時 View A 退步至 `1.69400`（主要傷到暖氣與風扇），但與 `inertia + sp_dyn` 合用時表現最佳（`all_v2` View A 室溫 `0.96884`、各折 `[1.27987, 1.5436, 1.70838, 1.5136, 2.0101]`）。
- **`all_v2_no_doy`**：View A 室溫微幅優於 `all_v2`（`0.96548` vs `0.96884`），但風扇在 View A 仍顯著依賴 `dayofyear`（`3.31656` vs `3.17070`），因此本輪選擇綜合雙視角最佳的 `all_v2` 進入 Target-Aware ES（後續仍須警惕 Q4 截斷風險並實測對照）。

### 5.2 `all_v2` + Target-Aware Early Stopping 表現與提交檔檢查

| 視角 | 設定 | 室溫 (0.4) | 冷氣 (0.2) | 暖氣 (0.2) | 風扇 (0.2) | **加權 MAE** | 平均 `best_iteration_`（室內 / 冷 / 暖 / 風扇） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **View A (`q1_group_ood`)** | 固定 300 樹 (`float64`) | 0.96884 | **0.56674** | 2.37380 | 3.17070 | 1.60978 | `300 / 300 / 300 / 300` |
| **View A (`q1_group_ood`)** | **TAES (`float32`)** | **0.91227** | 0.57223 | **2.34433** | **3.16398** | **1.58102** | **`956.2 / 400.0 / 335.4 / 195.4`** |
| **View C (`sep_forward`)** | 固定 300 樹 (`float64`) | 1.01192 | 3.12471 | 0.08864 | **3.97387** | 1.84221 | `300 / 300 / 300 / 300` |
| **View C (`sep_forward`)** | **TAES (`float32`)** | **0.95278** | **3.10207** | **0.08644** | 3.97724 | **1.81426** | **`1909.0 / 400.0 / 35.0 / 316.0`** |

View A TAES 各折詳細數據：
- `fold_weighted_maes`：`[1.24413, 1.50274, 1.67802, 1.47523, 2.01031]`
- `indoor_temperature`: `[940, 1324, 843, 906, 768]`；`cooling_energy`: `[400, 400, 400, 400, 400]`；`heating_energy`: `[31, 766, 385, 327, 168]`；`fan_energy`: `[97, 201, 231, 94, 354]`。

提交檔驗證與對照（`submissions/lightgbm_all_v2_viewA_5fold_taes.csv`，通過 883,200 筆、ID 唯一、全數有限值與非負檢查）：
- **Test Q4 預測均值**：`indoor_temperature = 70.32824`、`cooling_energy = 0.89032`、`heating_energy = 1.15301`、`fan_energy = 4.89691`。
- **`cooling_energy` 修正效果顯著**：先前的 `hvac_all_viewA_5fold_es.csv` 因 `cooling_energy` 在 Q1 提早停在 `25.2` 樹，導致 Test 冷氣均值掉到 `0.51547`；本次固定 400 樹保護後恢復至 **`0.89032`**（與未經 Q1 截斷的 `hvac_all_viewA_5fold.csv` 之 `0.93068` 一致；兩者逐列 MAD 為 `0.23060`）。
- 與前版 `hvac_all_viewA_5fold_es.csv`（LB `2.10320`）之逐列 MAD：`indoor=0.82946`, `cool=0.41899`, `heat=0.33611`, `fan=0.41716`。
- **實測 Kaggle Leaderboard（使用者回報）**：**`1.93369`**（較前版 `2.10320` 大幅降低 **`-0.16951`**、較最初 `lightgbm_baseline.csv` 之 `2.15367` 累計降低 **`-0.21998`**）。

---

## 6. 限制與後續方向

1. **未獨立測試「不含 `Group 3 (household_profile)` 的 `inertia + sp_dyn`」**：因 `plus_hh_prof` 單獨加入時會拉高 View A 誤差，建議後續補跑 `inertia + sp_dyn` 確認拿掉 `household_profile` 是否更優。
2. **外生 Lead 特徵合規性**：`Group 2` 使用了未來 1–2 小時 `Setpoint` 與 `Outdoor_Temperature`，建立在測試期提供完整時間軸外生特徵的前提上。
3. **單折切分不均與 `cooling` / `heating` ES 震盪**：View A 原 5 折的各折風扇與暖氣基準落差仍大（Fold 0=1.244 vs Fold 4=2.010），建議下一輪改採依氣候區與耗能強度分層之 Group 5-Fold，並進一步測試區域座標、氣候樣本加權與跨家族模型（CatBoost / XGBoost / 時序神經網路）。
