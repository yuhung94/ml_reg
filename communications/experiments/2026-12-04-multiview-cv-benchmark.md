# 多視角 CV 框架與基準／時間特徵評測

- **日期**：2026-12-04
- **狀態**：完成
- **程式**：[src/cv_eval.py](../../src/cv_eval.py)

---

## 1. 目的

針對先前僅使用單一「1–8 月訓練 → 9 月驗證」的盲區（9 月暖氣零值率 > 99%、無法檢驗跨戶冷季 OOD、無法檢驗 `dayofyear` 等單調時間特徵外推風險），建立統一的三視角驗證框架（View A + View B + View C），並重新評測現有 `baseline`、`hvac_all` 及其移除 `dayofyear` 的變體。

---

## 2. 資料來源與驗證切分設計

資料來源為 `data/raw/train.csv`（`1,315,200` 筆，200 戶）與 `data/raw/test.csv`（`883,200` 筆，200 戶）。時間欄位均以 UTC 解析；三個切分皆為完全確定性：

| 視角代號 | 名稱與角色 | 訓練集範圍 | 驗證集範圍 |
| --- | --- | --- | --- |
| **View A (`q1_group_ood`)** | **Q1 跨戶 OOD 5-Fold（主指標）**：模擬 Test Q4 住戶只見過暖季（Q2–Q3）、未見過冷季的跨戶泛化 | 其餘全部列（包含驗證戶之 Q2–Q3 與其餘 52–53 戶 Q1 + 全部 Q2–Q3 戶） | 具 Q1 資料的 66 戶依 `(q1_rows, household_id)` 排序後採 `index % 5` 分為 5 折，取各折住戶的 `Q1 (< 2017-04-01)` |
| **View B (`q1_time_extrap`)** | **純冷季反向時間外推**：測試全域缺少冬季訓練樣本時的跨季外推能力 | `timestamp >= 2017-04-01`（Q2–Q3，200 戶） | `timestamp < 2017-04-01`（Q1，66 戶） |
| **View C (`sep_forward`)** | **9 月前向對照**：與先前 [基線](2026-12-04-lightgbm-baseline.md) 與 [HVAC 消融](2026-12-04-hvac-feature-ablation.md) 完全對齊 | `timestamp < 2017-09-01`（1–8 月，178 戶） | `timestamp >= 2017-09-01`（9 月，200 戶） |

各切分實際筆數與有效標籤數（以 `indoor_temperature` 非缺失計算；四目標缺失列均相同）：

| 視角 | Fold | Fit 筆數 | Fit 有效標籤數 | Fit 戶數 | Val 筆數 | Val 有效標籤數 | Val 戶數 |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q1_group_ood` | 0 | 1,284,624 | 1,282,722 | 200 | 30,576 | 30,542 | 14 |
| `q1_group_ood` | 1 | 1,287,984 | 1,286,117 | 200 | 27,216 | 27,147 | 13 |
| `q1_group_ood` | 2 | 1,287,168 | 1,285,462 | 200 | 28,032 | 27,802 | 13 |
| `q1_group_ood` | 3 | 1,286,352 | 1,284,544 | 200 | 28,848 | 28,720 | 13 |
| `q1_group_ood` | 4 | 1,285,488 | 1,283,552 | 200 | 29,712 | 29,712 | 13 |
| `q1_time_extrap` | 0 | 1,170,816 | 1,169,341 | 200 | 144,384 | 143,923 | 66 |
| `sep_forward` | 0 | 1,042,656 | 1,040,937 | 178 | 272,544 | 272,327 | 200 |

View A 的 OOF 分數是將 5 折全部 `144,384` 筆（`143,923` 筆有效標籤）合併後計算單一整體 MAE 與加權分數，並同時記錄 5 折各自的加權 MAE。

---

## 3. 前處理、特徵組與模型設定

- **前處理與特徵計算**：呼叫 `src/hvac_features_experiment.py` 的 `make_features(pd.concat([train, test]))` 一次產生全部 18 個外生特徵（遇非 30 分鐘間隔即重置滑動窗口，不使用任何目標值）。
- **四組評測特徵變體**：
  1. `baseline`（11 特徵）：`household_id`（category）、`Schedule`（缺值填 `'missing'` 後轉 category）、`Indoor_CoolSetpoint`、`Indoor_HeatSetpoint`、`Outdoor_Temperature`、`Outdoor_Humidity`、`hour`、`dayofweek`、`dayofyear`、`cool_delta`、`heat_delta`。
  2. `baseline_no_doy`（10 特徵）：從 `baseline` 移除 `dayofyear`。
  3. `hvac_all`（18 特徵）：`baseline` 加上 `deadband`、`cool_sp_change`、`heat_sp_change`、`cool_delta_2h`、`cool_delta_4h`、`heat_delta_2h`、`heat_delta_4h`。
  4. `hvac_all_no_doy`（17 特徵）：從 `hvac_all` 移除 `dayofyear`。
- **模型與超參數（四目標各自獨立訓練）**：
  - `lightgbm.LGBMRegressor`：`objective='regression_l1'`、`n_estimators=300`、`learning_rate=0.05`、`num_leaves=31`、`random_state=42`、`n_jobs=4`、`verbosity=-1`，其餘沿用 LightGBM 預設。
  - 後處理：三個耗能目標預測以 `np.maximum(pred, 0.0)` 截斷為非負。
  - 評分：各目標 MAE 依官方權重 `0.40 * indoor_temperature + 0.20 * cooling_energy + 0.20 * heating_energy + 0.20 * fan_energy` 計算。

---

## 4. 執行指令與環境

- **環境**：macOS Python 3.12（`~/myenv/bin/python`，LightGBM 4.6.0、pandas 2.2.3、NumPy 2.1.3）。
- **執行指令**：

```bash
~/myenv/bin/python src/cv_eval.py
```

總執行時間：17 分 43 秒（特徵準備 3.4s；4 組變體依序費時 250.3s、234.5s、291.0s、276.9s）。

---

## 5. 實驗結果

### 5.1 三視角完整對照表（原始單位 MAE 與 Weighted MAE）

| 特徵變體 | 特徵數 | 驗證視角 | 室溫 MAE (0.4) | 冷氣 MAE (0.2) | 暖氣 MAE (0.2) | 風扇 MAE (0.2) | **加權 MAE** |
| --- | :---: | --- | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 11 | `q1_group_ood` (View A) | 1.17390 | 0.61083 | 2.51232 | 3.12007 | **1.71821** |
| `baseline_no_doy` | 10 | `q1_group_ood` (View A) | 1.29174 | 0.62757 | 2.51441 | 3.23236 | **1.79156** |
| `hvac_all` | 18 | `q1_group_ood` (View A) | **1.09325** | **0.59338** | 2.43934 | **3.09530** | **1.66290** |
| `hvac_all_no_doy` | 17 | `q1_group_ood` (View A) | 1.17900 | 0.61279 | **2.39856** | 3.22986 | **1.71984** |
| `baseline` | 11 | `q1_time_extrap` (View B) | 1.16532 | 0.62511 | 2.47361 | 3.23600 | **1.73307** |
| `baseline_no_doy` | 10 | `q1_time_extrap` (View B) | 1.29024 | 0.63391 | 2.40900 | 3.24904 | **1.77448** |
| `hvac_all` | 18 | `q1_time_extrap` (View B) | **1.12882** | **0.60639** | 2.37918 | **3.20995** | **1.69063** |
| `hvac_all_no_doy` | 17 | `q1_time_extrap` (View B) | 1.21199 | 0.60949 | **2.36940** | 3.26054 | **1.73268** |
| `baseline` | 11 | `sep_forward` (View C) | 1.19424 | 3.35920 | **0.08767** | 4.13928 | **1.99492** |
| `baseline_no_doy` | 10 | `sep_forward` (View C) | 1.20958 | 3.33191 | 0.08879 | 4.13189 | **1.99435** |
| `hvac_all` | 18 | `sep_forward` (View C) | **1.12093** | 3.25575 | 0.08807 | **4.07528** | **1.93219** |
| `hvac_all_no_doy` | 17 | `sep_forward` (View C) | 1.14712 | **3.22707** | 0.08913 | 4.07606 | **1.93730** |

### 5.2 View A（5-Fold Q1 跨戶 OOD）各折加權 MAE

| 特徵變體 | Fold 0 (14戶) | Fold 1 (13戶) | Fold 2 (13戶) | Fold 3 (13戶) | Fold 4 (13戶) | 整體 OOF 加權 MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 1.40475 | 1.68181 | 1.82949 | 1.57639 | 2.10661 | 1.71821 |
| `baseline_no_doy` | 1.48800 | 1.76250 | 1.87989 | 1.60040 | 2.23229 | 1.79156 |
| `hvac_all` | **1.34305** | **1.63992** | **1.76607** | **1.53432** | **2.04044** | **1.66290** |
| `hvac_all_no_doy` | 1.40666 | 1.66853 | 1.79562 | 1.53889 | 2.19266 | 1.71984 |

---

## 6. 關鍵結論與詮釋

1. **Sanity Check 精確對齊**：`sep_forward` 上 `baseline`（`1.99492`）與 `hvac_all`（`1.93219`）與先前獨立腳本跑出的數值完全一致（至小數第五位），確認三視角框架與特徵工程實作無誤。
2. **`hvac_all`（deadband + setpoint change + 2h/4h rolling gap）在冷季同樣全面勝出**：
   - 在模擬未知冷季住戶的 **View A**，`hvac_all` 將加權 MAE 從 `1.71821` 降至 **`1.66290`**（**-0.05531**），5 個 fold 全數改善，且暖氣 MAE 從 `2.51232` 降至 `2.43934`（在舊的 9 月驗證中這項增益完全被掩蓋）。
   - 在 **View B**（完全沒有 Q1 訓練樣本），`hvac_all` 也從 `1.73307` 降至 **`1.69063`**（**-0.04244**），證明這組物理特徵具有跨季節外推力。
3. **關於 `dayofyear` 的重要發現（Observed vs Inferred）**：
   - **觀測事實**：直接移除 `dayofyear` 會讓 **暖氣 MAE 在 View A 與 View B 雙雙變好**（`hvac_all` vs `hvac_all_no_doy`：View A 暖氣 `2.43934 → 2.39856`、View B 暖氣 `2.37918 → 2.36940`、`baseline` View B 暖氣 `2.47361 → 2.40900`）；但卻會讓 **`indoor_temperature` 與 `fan_energy` 變差**（`hvac_all` View A `indoor` `1.09325 → 1.17900`、`fan` `3.09530 → 3.22986`），導致總加權 MAE 在三個視角上目前仍是有 `dayofyear` 較佳（僅 `baseline` View C 略好 `0.00057`）。
   - **機制推論**：View A 與 View B 之所以仍受惠於 `dayofyear`，是因為在 View A 中其餘 52–53 戶有直接提供 `dayofyear ∈ [1, 90]` 的冬季標籤；而在 View B 中，樹模型會把未見過的 Q1（`dayofyear < 91`）全數導向最左葉節點（即 4 月初春），誤打誤撞比夏天平均更接近 Q1。然而這無法保證在 **Test Q4（`dayofyear ∈ [274, 365]`）** 成立，因為 Q4 會被導向「9 月底（夏末初秋）」葉節點而非「4 月初春」。
   - **後續實驗方向**：不應只是單純「拔掉 `dayofyear`」留下資訊真空，而應**用無外推截斷風險的物理季節代理特徵取代 `dayofyear`**（例如 `cos(2π * dayofyear / 365)` —— 11–12 月與 1–2 月具有對稱重疊值域，以及跨 `24h / 72h / 7d` 的長期室外溫度／溫差滾動統計）。

---

## 7. 限制與注意事項

- 目前評測僅固定在預設 LightGBM L1（300 棵樹、無 early stopping、無住戶統計/多日慣性特徵）的條件下進行。
- 單組變體在 `n_jobs=4` 跑完 28 個 LightGBM 模型約需 4–4.9 分鐘；後續做快速特徵消融時可優先指定 `--variants` 或先以 View A + View B 搭配較高 `n_jobs` 篩選後再跑完整對照。
