# 初始探索性資料分析（EDA）與指標對齊

## 目的

針對 200 戶住宅 HVAC 30 分鐘面板時間序列（`train.csv` 2017-01–09 預測 `test.csv` 2017-10–12），進行結構完整性、時間覆蓋、缺失與異常值、類別特徵、目標分佈與物理關聯，以及跨季節分佈偏移（Distribution Shift）檢查，並結合 [dataset.md](../../docs/dataset.md) 的官方評分指標（Weighted MAE），作為驗證策略（CV）、特徵工程與建模設計依據。

## 方法

撰寫並執行向量化探索腳本 [src/eda.py](../../src/eda.py)，涵蓋六個分析維度：

1. **Schema & Integrity**：檢查資料維度、型別、主鍵 `id` 唯一性與 `sample_submission.csv` 對齊情況、`(household_id, timestamp)` 重複值，以及 train/test 住戶覆蓋度。
2. **Temporal Coverage & Panel Completeness**：檢查全域時間網格覆蓋率、各月筆數與活躍戶數、單戶資料筆數與跨季分佈，以及各戶內部時間間隔是否連續。
3. **Missing Values & Feature Distributions / Anomalies**：統計各欄位缺值比例、數值分位數，並檢查物理邏輯異常（如 `Indoor_CoolSetpoint < Indoor_HeatSetpoint`、濕度或氣溫極端值）。
4. **Categorical Feature (`Schedule`) Analysis**：統計主要排程類別、`custom_*` 分布，以及 `test.csv` 中未見類別（unseen categories）佔比。
5. **Target Variable Distributions & Physical Relationships**：統計 4 個目標的分佈、零值比例、負值檢查、各月均值與零值率變化、物理共現規則，以及與溫差特徵的 Pearson / Spearman 相關性。
6. **Seasonal Distribution Shift & Timezone Signal**：比較 Train Q1–Q3 與 Test Q4 特徵分佈、計算 `test.csv` 室外溫度相對於全域與單戶訓練範圍的 Out-of-Range（OOD）比例，並檢視各戶室外溫度日峰值對應的 UTC 小時。

## 資料與設定

- 資料檔案：
  - `data/raw/train.csv`：`(1,315,200, 12)`
  - `data/raw/test.csv`：`(883,200, 8)`
  - `data/raw/sample_submission.csv`：`(883,200, 5)`
- 執行環境：`~/myenv/bin/python`（pandas `2.2.3`、numpy `2.1.3`）
- 官方指標（來自 [dataset.md](../../docs/dataset.md)）：
  $$\text{score} = 0.40\,\operatorname{MAE}_{\text{indoor\_temperature}} + 0.20\,\operatorname{MAE}_{\text{cooling\_energy}} + 0.20\,\operatorname{MAE}_{\text{heating\_energy}} + 0.20\,\operatorname{MAE}_{\text{fan\_energy}}$$
  所有預測值須為有限數值，且三項耗能預測值不得小於 0。

## 執行方式

```bash
~/myenv/bin/python src/eda.py
```

## 主要結果

### 1. 結構與主鍵完整性
- `id` 在 train（1,315,200 筆）與 test（883,200 筆）皆唯一且無重疊；`test['id']` 與 `sample_submission['id']` 完全一致。
- train 與 test 皆無重複的 `(household_id, timestamp)`。
- train 與 test 涵蓋完全相同的 200 戶（`household_id` 1–200）。

### 2. 時間覆蓋與階梯式加入（Staggered Start）
- `test.csv`（2017-10-01 至 2017-12-31）為 100% 完整網格（200 戶 × 4,416 步 = 883,200 筆）。
- `train.csv`（2017-01-01 至 2017-09-30）總覆蓋率為 **50.18%**（1,315,200 / 2,620,800），但並非隨機缺段，而是**住戶依序於不同時間加入，一旦開始即連續無斷點**：
  - 單戶內連續兩筆的時間差全部為 30 分鐘（`>30min gaps = 0`）。
  - 活躍戶數隨月份線性增加：1 月 23 戶（5.92%）→ 2 月 43 戶 → 3 月 66 戶 → 4 月 88 戶 → 5 月 111 戶 → 6 月 133 戶 → 7 月 155 戶 → 8 月 178 戶 → 9 月 200 戶（94.63%）。
  - 單戶訓練筆數：最少 **48 筆（僅 1 天）**、25% 分位 3,300 筆、中位數 6,576 筆、最多 13,104 筆（完整 9 個月）。
  - 跨季覆蓋：僅 **66 戶（33%）** 同時有 Q1+Q2+Q3；**67 戶（33.5%）** 只有 Q2+Q3；**67 戶（33.5%）** 只有 Q3（亦即 **67% 住戶完全沒看過 Q1 冬季**）。

### 3. 缺值與特徵異常檢查
- 特徵缺值率皆極低（< 0.5%）：
  - `Schedule`：train 5,626（0.4278%）、test 4,387（0.4967%）
  - `Indoor_CoolSetpoint`：train 2,348（0.1785%）、test 1,609（0.1822%）
  - `Indoor_HeatSetpoint`：train 4,261（0.3240%）、test 1,215（0.1376%）
  - `Outdoor_Temperature` 與 `Outdoor_Humidity`：train 1,057（0.0804%）、test 720（0.0815%）
- 目標值缺失：`train.csv` 中共有 **1,936 筆（0.1472%）** 同時缺少全部 4 個目標欄位。
- 物理邏輯檢查：`Outdoor_Humidity` 全在 `[1, 100]` 內、`Outdoor_Temperature` 在 `[-17, 112]` °F 內無極端離群；`Indoor_CoolSetpoint < Indoor_HeatSetpoint` 在 train 佔 1.0175%（13,382 筆）、test 佔 1.0105%（8,925 筆），屬一致現象；`Cool == Heat` 在 train 佔 6.41%、test 佔 8.65%。

### 4. `Schedule` 類別分析
- 前三大類別佔約 95.4%：`Home`（train 50.31% / test 48.98%）、`Sleep`（34.06% / 34.87%）、`Away`（10.99% / 10.77%）。
- train 有 65 個非空類別（61 個 `custom_*`），test 有 63 個（59 個 `custom_*`），共有 56 個交集；test 中未在 train 出現的 7 個類別僅佔 **3,111 筆（0.3522%）**。

### 5. 目標分佈、零膨脹與物理關聯
- 數值統計（無負值）：
  - `indoor_temperature`：mean `72.741`、std `3.832`、range `[54.5, 92.0]`（1%–99%：`63.33–82.00`）。
  - `cooling_energy`：mean `4.892`、std `9.419`、range `[0.0, 60.0]`、零值率 **70.04%**（95%–99% 皆為 `30.0`）。
  - `heating_energy`：mean `0.537`、std `3.071`、range `[0.0, 60.0]`、整體零值率 **95.08%**；但按月看，1 月零值率為 **57.11%**（mean `5.4615`），7 月為 99.70%（mean `0.0108`）。
  - `fan_energy`：mean `8.082`、std `10.169`、range `[0.0, 30.0]`、零值率 **44.79%**（95%–99% 皆為 `30.0`）。
- 物理共現與相關性：
  - `cooling_energy > 0 & heating_energy > 0` 僅 212 筆（0.0161%），幾乎互斥。
  - `cooling > 0 或 heating > 0` 時 `fan == 0` 僅 0.4427%，代表冷暖氣啟動時風扇幾乎必運轉；但有 **20.93%**（275,225 筆）為單純開風扇（`fan > 0` 而冷暖氣皆 0）。
  - Pearson / Spearman 相關性：`cooling_energy` 與 `fan_energy` Pearson 達 **0.7103**；`cool_diff = Outdoor_Temperature - Indoor_CoolSetpoint` 與 `cooling_energy` Spearman 達 **0.6418**；`Outdoor_Temperature` 與 `indoor_temperature` Spearman 達 **0.6101**。

### 6. 季節分佈偏移（Shift）與時區訊號
- Test Q4 的 `Outdoor_Temperature`（mean `52.03`°F、median `53.0`°F、range `[-17.0, 107.0]`°F）最接近 **Train Q1**（mean `51.07`°F、median `52.0`°F、range `[2.0, 92.0]`°F），遠低於 Train Q2（`65.45`°F）與 Q3（`72.35`°F）。
- 若以全域 train 範圍 `[2.0, 112.0]`°F 來看，test 僅 **0.89%**（7,848 筆）落在範圍外；但若以**各戶自身在 train 看過的溫度 `[min, max]`** 來看，test 有 **24.45%**（215,940 筆）落在該戶訓練範圍外，其中 **24.30%**（214,605 筆）低於該戶在 train 見過的最低室外溫度。
- 各戶 test 室外溫度平均日峰值集中在 UTC `12–16` 點（14 點 99 戶、15 點 68 戶、13 點 20 戶、16 點 9 戶、12 點 4 戶），顯示 200 戶大多對應北美多時區，UTC 時間存在數小時日照相位差（跨戶不宜死記單一 UTC 小時，須考量日峰值對齊或相對時間特徵）。

### 對後續實驗的關鍵啟示
1. **損失函數與目標處理**：官方指標是原始單位的 Weighted MAE，訓練樹模型或神經網路應優先採用 **L1 / MAE loss**（而非 MSE），且須過濾 1,936 筆目標為 NaN 的訓練列（但計算時序 lag/rolling 特徵前須保留這 1,936 筆以維持連續 30 分鐘時間軸）。
2. **驗證策略（CV）**：不可使用隨機 K-Fold；且不能只驗證 9 月（Q3 暖氣幾乎為 0，無法反映 Q4 暖氣權重 20% 的真實表現）。應同時涵蓋含冷季的時期（如 Q1/Q2 轉季）與模擬「未見冷季的住戶」場景。
3. **特徵與外推泛化**：因 67% 住戶沒看過 Q1、且 24.30% test 低於單戶訓練最低溫，模型必須仰賴跨戶可遷移的物理特徵（溫差 `cool_diff`/`heat_diff`、熱慣性 lag/rolling 統計），避免讓模型用 `household_id` 記憶季節均值或使用單調遞增的日期特徵。
4. **後處理**：須滿足 `>= 0` 約束；另可於 CV 驗證耗能上界截斷（`fan <= 30`、`cooling/heating <= 60`）與極小值歸零門檻對 Weighted MAE 的影響。

## 限制與待辦

- 本次分析皆為數值統計與表格彙總，尚未繪製單戶典型時序曲線或季節殘差圖。
- 尚未深入檢查 `custom_*` 排程對各戶 setpoint 的語意映射與目標 missing 的集中分佈住戶。
- 下一步：依上述發現設計合理的驗證切分（CV），並建立對齊 Weighted MAE 的 LightGBM L1 Baseline。
