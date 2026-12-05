# P1：Two-Stage OOF 目標間物理耦合串接實驗

- **日期**：2026-12-05
- **狀態**：完成
- **程式**：[src/p1_two_stage.py](../../src/p1_two_stage.py)
- **產出提交檔**：`submissions/lightgbm_p1_all4_v2_nodoy_reg_5fold_taes.csv`（`43,521,674 bytes`，`883,200` 筆，通過 `sample_submission.csv` ID 對齊、有限值與非負檢查）

---

## 1. 目的

在 P0 鎖定的單階段底座 **`v2_nodoy_reg`**（`62` 特徵、`--no-doy`、`colsample_bytree=0.8, subsample=0.8, subsample_freq=1`，`region_load_viewA` `1.57458`、View C `1.77832`、Kaggle LB **`1.84887`**）上，建置**嚴格無洩漏、排除自身目標（cross-target only）**的 Two-Stage OOF 物理耦合管線：
1. 比較兩種無洩漏 Stage 1 OOF 生成架構：
   - **`s1_group5`**（200 戶 5-Fold Group OOF，整戶 1–9 月完全隔離）
   - **`s1_calib`**（貼近 Test Q4 全 200 戶皆有訓練期歷史的校準式 OOF：View A 由 Q1 跨戶 5-Fold + 僅用 Q2–Q3 的 6-Fold LOMO 拼接；View C 僅在 1–8 月內以雙月區塊與全 1–8 月產出，零 9 月洩漏）
2. 比較兩種 Stage 2 特徵集（`core` 純即時物理耦合 vs `full` 含時序滾動與 1 步 Lead）及兩種 `colsample_bytree`（`0.8` vs `0.7`）。
3. 採行**雙視角嚴格門檻（Dual-View Gate）**：唯獨在 `region_load_viewA` 與 View C (`sep_forward`) 同時勝過 `v2_nodoy_reg` 之目標才予保留。

---

## 2. 資料來源、Stage 1 架構與 Stage 2 耦合特徵

- **資料來源**：`data/raw/train.csv`（`1,315,200` 筆，200 戶）與 `data/raw/test.csv`（`883,200` 筆，200 戶）。
- **Stage 1 模型與固定樹數**：各目標獨立 L1 LightGBM（`learning_rate=0.05, num_leaves=31, force_col_wise=True, colsample_bytree=0.8, subsample=0.8, subsample_freq=1, random_state=42`，其餘沿用 LightGBM `4.6.0` 預設），固定樹數以防 ES 驗證洩漏：`indoor_temperature=850`, `cooling_energy=400`, `heating_energy=350`, `fan_energy=300`，耗能預測截斷至 `>= 0`。
- **5 個平行 Stage 1 工作（於 `ws1`–`ws5` 各 `72` 執行緒執行，總耗時 `8m26s`）**：
  1. `group5_va`（`ws1`，`296.7s`）：與 `region_load_viewA` 對齊的 200 戶 5-Fold Group OOF（每折 40 戶全期隔離），同時保存 `test_mean` 與單折未見戶 `test_oof`。
  2. `group5_vc`（`ws2`，`320.5s`）：僅於 `Jan–Aug`（`< 2017-09-01`）執行 200 戶 5-Fold Group OOF 與 5 折平均預測 `Sep`。
  3. `calib_va_q1`（`ws3`，`492.9s`）：於 `region_load_viewA` 5 折預測 Q1 驗證戶（保留其 Q2–Q3）及 Test Q4（`test_mean`）。
  4. `calib_va_q23`（`ws4`，`500.8s`）：嚴格排除全部 Q1 列，於 Q2–Q3（4–9 月）執行 6-Fold Leave-One-Month-Out 預測各月。
  5. `calib_vc`（`ws5`，`336.9s`）：嚴格僅於 `Jan–Aug` 執行 4 折雙月區塊（`1-2, 3-4, 5-6, 7-8`）OOF 及全 `Jan–Aug` 訓練預測 `Sep`。
- **Stage 2 跨目標耦合特徵（嚴格排除自身目標 `s1_<target>`，皆為 `float32`）**：
  - `fan_energy`（排除 `s1_fan`）：
    - `core`（10 個，總 72 維）：`s1_indoor`, `s1_cool`, `s1_heat`, `s1_hvac_sum` (`cool+heat`), `s1_hvac_max`, `s1_hvac_diff` (`cool-heat`), `s1_in_minus_cool_sp`, `s1_heat_sp_minus_in`, `s1_in_minus_out`, `s1_in_pos_in_db` (`(s1_indoor - HeatSetpoint) / max(deadband, 0.5)`)
    - `full`（+6 個 = 16 個，總 78 維）：`s1_hvac_sum_2h`, `s1_hvac_sum_4h`, `s1_indoor_2h_mean`, `s1_indoor_diff_1h`, `s1_hvac_sum_diff_1h`, `s1_hvac_sum_lead_1`
  - `indoor_temperature`（排除 `s1_indoor`）：`core` 6 個（`s1_cool, s1_heat, s1_fan, s1_hvac_sum, s1_hvac_max, s1_hvac_diff`）；`full` +5 = 11 個（`s1_hvac_sum_{2h,4h,diff_1h,lead_1}`, `s1_fan_2h`）。
  - `cooling_energy`（排除 `s1_cool`）與 `heating_energy`（排除 `s1_heat`）：`core` 7 個；`full` +3 = 10 個。
  - View C 的 Stage 2 衍生特徵嚴格僅在 `train` 內部依連續 30 分鐘 `segment` 計算（不接觸 `test` 任何時間步）。

---

## 3. Stage 2 超參數、評分與執行環境

- **Stage 2 訓練設定**：各目標獨立 L1 LightGBM，`learning_rate=0.05`, `num_leaves=31`, `force_col_wise=True`, `subsample=0.8, subsample_freq=1, random_state=42`，TAES 配置沿用 `indoor=(2000,50), cool=(400,0), heat=(2000,50), fan=(2000,50)`，測試 `colsample_bytree ∈ {0.8, 0.7}`。
- **評分方式**：Pooled OOF MAE（`region_load_viewA` 與 `sep_forward`）及 0.4/0.2/0.2/0.2 Weighted MAE，與鎖定基準 `v2_nodoy_reg`（View A `1.57458` / View C `1.77832`）對照。
- **執行環境與指令**：`ws1`–`ws5`（Dual Intel Xeon Platinum 8352V，144 logical CPUs / 755 GiB RAM，`@student nproc = 2048`），每機 1 進程 `OMP_NUM_THREADS=72 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python src/p1_two_stage.py ... --n-jobs 72`。Wave 1 耗時 `8m26s`；Wave 2 五機平行耗時 `11m43s`。

---

## 4. 實驗結果

### 4.1 Wave 1：Stage 1 OOF 診斷

| Stage 1 工作 | 驗證區段 | 室溫 (0.4) | 冷氣 (0.2) | 暖氣 (0.2) | 風扇 (0.2) | Weighted MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `group5_va` | Q1 OOF (`66` 未見戶) | 1.73500 | 0.59862 | 2.83708 | 6.73945 | 2.72903 |
| `group5_va` | Q2–Q3 OOF (`200` 未見戶) | 1.51287 | 3.59575 | 0.19747 | 6.02575 | 2.56894 |
| `group5_vc` | Jan–Aug OOF | 1.56211 | 3.15603 | 0.58769 | 6.11819 | 2.59723 |
| `group5_vc` | Pred Sep | 1.02435 | 3.17616 | 0.09279 | 4.32472 | 1.92847 |
| `calib_va_q1` | Q1 OOF（保留 Q2–Q3 校準） | **0.91310** | **0.57124** | **2.40125** | **3.19904** | **1.59955** |
| `calib_va_q23` | Q2–Q3 LOMO OOF | 0.90595 | 3.01427 | 0.18054 | 3.64877 | 1.73110 |
| `calib_vc` | Jan–Aug OOF | 0.97310 | 2.81115 | 0.47871 | 3.81663 | 1.81054 |
| `calib_vc` | Pred Sep | 1.01778 | 3.13243 | 0.09319 | 3.98714 | 1.84966 |

判讀：`group5` 因整戶抽離使 Stage 1 完全看不到 `household_id` 歷史，導致 `train_oof`（`2.72903`）與實際全 200 戶皆見過訓練集之 Test Q4 存在落差；而 `calib` 則保持乾淨校準精度（`1.59955` / `1.73110`）。

### 4.2 Wave 2：5 組 Stage 2 雙視角整體與逐目標對照（對照基準 `v2_nodoy_reg`）

| 實驗名稱（工作站） | 特徵 / `colsample` | 全 4 目標 View A | Δ View A | 全 4 目標 View C | Δ View C | 雙視角選拔後 View A / View C | 通過雙視角門檻目標 (`dual_pass`) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | --- |
| *底座：`v2_nodoy_reg`* | 62 維 / `0.8` | 1.57458 | 0.00000 | 1.77832 | 0.00000 | `1.57458 / 1.77832` | — |
| `p1_group5_full`（`ws1`） | `full` / `0.8` | 1.55844 | -0.01614 | 2.00895 | +0.23063 | `1.56593 / 1.77828` | `heating` |
| `p1_calib_full`（`ws2`） | `full` / `0.8` | 1.52418 | -0.05040 | 1.81245 | +0.03413 | `1.55614 / 1.77224` | `indoor, cool, heat` |
| `p1_calib_core`（`ws3`） | `core` / `0.8` | 1.52646 | -0.04812 | 1.77273 | -0.00559 | `1.55165 / 1.77174` | `indoor, cool, heat` |
| `p1_calib_full_col07`（`ws4`） | `full` / `0.7` | 1.51204 | -0.06254 | 1.77733 | -0.00099 | `1.54839 / 1.76936` | `cool, heat` |
| **`p1_calib_core_col07`（`ws5`）** | `core` / `0.7` | **1.50558** | **-0.06900** | **1.77204** | **-0.00628** | **`1.50558 / 1.77204`** | **`indoor, cool, heat, fan`（全 4 項通過）** |

各組逐目標明細（括號內為相對 `v2_nodoy_reg` 之差值）：

| 實驗名稱 | View A 室溫 / 冷氣 / 暖氣 / 風扇 | View C 室溫 / 冷氣 / 暖氣 / 風扇 |
| --- | --- | --- |
| *底座：`v2_nodoy_reg`* | `0.90616 / 0.57124 / 2.39086 / 3.09851` | `1.00206 / 3.13243 / 0.08750 / 3.66756` |
| `p1_group5_full` | `0.90616 (+0.00000) / 0.54939 (-0.02185) / 2.34758 (-0.04328) / 3.08291 (-0.01560)` | `1.00595 (+0.00389) / 4.17926 (+1.04683) / 0.08731 (-0.00019) / 3.76628 (+0.09872)` |
| `p1_calib_full` | `0.90308 (-0.00308) / 0.52492 (-0.04632) / 2.35111 (-0.03975) / 2.93873 (-0.15978)` | `0.99948 (-0.00258) / 3.10757 (-0.02486) / 0.08710 (-0.00040) / 3.86864 (+0.20108)` |
| `p1_calib_core` | `0.90573 (-0.00043) / 0.51794 (-0.05330) / 2.33032 (-0.06054) / 2.97258 (-0.12593)` | `0.99831 (-0.00375) / 3.10747 (-0.02496) / 0.08704 (-0.00046) / 3.67254 (+0.00498)` |
| `p1_calib_full_col07` | `0.91286 (+0.00670) / 0.51901 (-0.05223) / 2.31210 (-0.07876) / 2.90337 (-0.19514)` | `1.01168 (+0.00962) / 3.08817 (-0.04426) / 0.08697 (-0.00053) / 3.68814 (+0.02058)` |
| **`p1_calib_core_col07`** | **`0.90278 (-0.00338) / 0.51991 (-0.05133) / 2.30890 (-0.08196) / 2.89353 (-0.20498)`** | **`0.99711 (-0.00495) / 3.11480 (-0.01763) / 0.08692 (-0.00058) / 3.66427 (-0.00329)`** |

`p1_calib_core_col07` View A TAES 各折樹數：`indoor=[536, 807, 807, 1073, 802]`, `cool=[400]*5`, `heat=[796, 848, 682, 63, 465]`, `fan=[116, 149, 604, 250, 160]`（View C：`indoor=2000, cool=400, heat=2, fan=1551`）。

### 4.3 Test Q4 預測統計與與 LB `1.84887` 差異（`p1_calib_core_col07`）

- 提交檔：`submissions/lightgbm_p1_all4_v2_nodoy_reg_5fold_taes.csv`
- **Test Q4 預測均值與逐列 MAD（對照 `v2_nodoy_reg`，LB `1.84887`）**：
  - `indoor_temperature`：`70.03237` vs `70.01772`（`+0.01467`，`MAD=0.17406`）
  - `cooling_energy`：`0.79353` vs `0.85185`（`-0.05832`，`MAD=0.30047`）
  - `heating_energy`：`1.48450` vs `1.40153`（`+0.08297`，`MAD=0.37201`）
  - `fan_energy`：`5.21112` vs `4.94558`（`+0.26554`，`MAD=1.15438`）

---

## 5. 結論、門檻判讀與限制

1. **P1 通過雙視角嚴格門檻，且全 4 個目標同時受惠**：
   - 採用 `s1_calib`＋`core` 即時物理耦合＋強特徵抽樣正則化 `colsample_bytree=0.7`（`p1_calib_core_col07`），不僅達成 **4/4 目標在 View A 與 View C 雙雙改善**，更將 `region_load_viewA` Weighted MAE 從 `1.57458` 暴降至 **`1.50558`**（**`-0.06900`**！其中 `fan_energy` 降 **`-0.20498`**、`heating_energy` 降 **`-0.08196`**、`cooling_energy` 降 **`-0.05133`**、`indoor_temperature` 降 `-0.00338`），View C 亦同步降至 **`1.77204`**（`-0.00628`）。
2. **`core` vs `full` 與 `colsample=0.7` 的關鍵洞察**：
   - `full` 的 Stage 1 滾動／Lead 特徵雖進一步壓低 Q1，但在跨季 9 月（View C）容易對 Stage 1 時序誤差過擬合（`p1_calib_full` 風扇 View C 退 `+0.20108`）；改回精簡的 `core` 即時耦合特徵並將 `colsample_bytree` 降為 `0.7` 後，成功在維持跨目標物理資訊的同時抑制對 Stage 1 雜訊的依賴。
3. **限制與後續注意**：
   - `s1_calib_va_q1` 用於填補 `train` Q1 Stage 1 預測時，折 `k != f` 的 Stage 1 曾見過驗證折 `f` 的 Q1 標籤（屬標準 Stage 1 OOF stacking 結構，驗證當折 `f` 之 `s1` 仍嚴格未見該折 Q1，且完全獨立於 `train` 校準的 View C 亦證實 4/4 目標皆有正收益）；實際 Test Q4 泛化效果待上傳 `submissions/lightgbm_p1_all4_v2_nodoy_reg_5fold_taes.csv` 實測 Kaggle LB 確認。
