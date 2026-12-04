# 資料集說明

資料來自 200 戶匿名住宅在 2017 年的 HVAC 運轉紀錄，每 30 分鐘一筆。住宅以匿名化的 `household_id`（1–200）識別，每筆觀測值以唯一的 `id` 識別。

## 資料切分

| 檔案 | 期間 | 筆數 | 說明 |
| --- | --- | ---: | --- |
| `train.csv` | 2017-01-01 – 2017-09-30 | 1,315,200 | 包含特徵與目標值 |
| `test.csv` | 2017-10-01 – 2017-12-31 | 883,200 | 只有特徵；200 戶 × 92 天的完整資料 |
| `sample_submission.csv` | — | 883,200 | 提交格式範例；數值皆為佔位值（0），不代表有效預測 |

這是一個時間外推任務：模型以前三季的資料訓練，預測第四季。訓練期與測試期的季節條件不同，例如冷、暖氣需求的比例，因此模型需要具備跨時間的泛化能力。

## 欄位說明

| 欄位 | 出現位置 | 說明 |
| --- | --- | --- |
| `id` | train、test | 唯一的資料列 ID，也是提交檔的 ID 欄位 |
| `timestamp` | train、test | 每 30 分鐘的觀測時間，採 UTC，例如 `2017-01-01 00:00:00+00:00` |
| `household_id` | train、test | 穩定且匿名化的住宅 ID，建議視為類別型特徵 |
| `Schedule` | train、test | 設備運轉排程類別，主要為 `Home`、`Sleep`、`Away`，另有 `custom_xxx` 自訂類別與缺值 |
| `Indoor_CoolSetpoint` | train、test | 室內冷氣設定溫度（°F） |
| `Indoor_HeatSetpoint` | train、test | 室內暖氣設定溫度（°F） |
| `Outdoor_Temperature` | train、test | 室外溫度（°F） |
| `Outdoor_Humidity` | train、test | 室外相對濕度（%） |
| `indoor_temperature` | 僅 train | 預測目標：室內溫度（°F） |
| `cooling_energy` | 僅 train | 預測目標：冷氣耗能 |
| `heating_energy` | 僅 train | 預測目標：暖氣耗能 |
| `fan_energy` | 僅 train | 預測目標：風扇耗能 |
