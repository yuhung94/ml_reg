# LightGBM 初始基線

日期：2026-12-04；狀態：初始基線完成，後續方法比較待執行。

## 目的與資料

建立不使用測試期目標 lag 的時間外推基線。資料為 `data/raw/train.csv`，測試預測使用 `data/raw/test.csv`。原始程式為 `src/baseline.py`；四個目標各訓練一個模型。每個模型僅使用該目標非缺失的資料列；評分時亦排除該目標缺失的驗證列。

## 驗證設計

依 UTC timestamp 切分，不隨機打亂，也沒有交叉驗證或 early stopping：

| 區段 | 期間（含首尾） | 所有資料列 | 四個目標各自的有效標籤數 | 住戶數 |
| --- | --- | ---: | ---: | ---: |
| 訓練 | 2017-01-01 00:00 至 2017-08-31 23:30 | 1,042,656 | 1,040,937 | 178 |
| 驗證 | 2017-09-01 00:00 至 2017-09-30 23:30 | 272,544 | 272,327 | 200 |

驗證有部分住戶未出現在訓練段。全域中位數對照對每個目標取訓練段非缺失標籤的中位數，對所有驗證列輸出同一個值。

## 特徵與前處理

共 11 個特徵；時間由 `timestamp` 解析為 UTC。未使用 `id`、目標 lag、天氣歷史或滾動特徵。

| 特徵 | 處理方式 |
| --- | --- |
| `household_id` | 轉為 pandas category，作為類別特徵 |
| `Schedule` | 缺值填入 `missing`，轉為 category |
| `Indoor_CoolSetpoint`、`Indoor_HeatSetpoint` | 原始設定溫度 |
| `Outdoor_Temperature`、`Outdoor_Humidity` | 原始室外溫度與濕度 |
| `hour` | UTC 小時 + 分鐘 / 60 |
| `dayofweek` | UTC 星期，週一為 0 |
| `dayofyear` | UTC 一年中的第幾天 |
| `cool_delta` | `Outdoor_Temperature - Indoor_CoolSetpoint` |
| `heat_delta` | `Indoor_HeatSetpoint - Outdoor_Temperature` |

數值缺失未另行填補，由 LightGBM 處理；訓練與預測均透過同一特徵函式處理。

## 模型與執行

使用 `lightgbm.LGBMRegressor`，每個目標一個獨立模型：

| 參數 | 值 |
| --- | --- |
| `objective` | `regression_l1` |
| `n_estimators` | 300 |
| `learning_rate` | 0.05 |
| `num_leaves` | 31 |
| `random_state` | 42 |
| `n_jobs` | 4 |
| `verbosity` | -1 |

其他參數沿用 LightGBM 預設，未調參。環境版本：LightGBM 4.6.0、pandas 2.2.3、NumPy 2.1.3。執行：

```bash
~/myenv/bin/python src/baseline.py --iterations 300 --submit
```

先在時間切分上評估，接著使用全部 `train.csv` 各自重新訓練四個模型，預測測試集。三個耗能預測截斷為不小於零；依 sample submission 的 ID 順序合併，檢查 ID 唯一、筆數與預測有限值，輸出 `submissions/lightgbm_baseline.csv`。

## 結果

每個目標先以原始單位計算 MAE，依序以 0.4、0.2、0.2、0.2 加權。

| 模型 | 室溫 MAE | 冷氣 MAE | 暖氣 MAE | 風扇 MAE | 加權 MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全域中位數 | 2.6071 | 5.2293 | 0.0870 | 7.8273 | 3.6716 |
| LightGBM | 1.1942 | 3.3592 | 0.0877 | 4.1393 | 1.9949 |

提交 `submissions/lightgbm_baseline.csv` 後，使用者回報的 leaderboard 分數為 **2.15367**。榜別與提交時間未提供；此分數與上表的本地 9 月驗證分數屬於不同評估。

## 限制與後續

9 月無法代表第四季冬季或低溫外推，結果不等於 leaderboard 分數。尚未比較 CatBoost、逐戶中位數、滯後特徵、Q1 驗證、兩階段模型、序列或物理方法。
