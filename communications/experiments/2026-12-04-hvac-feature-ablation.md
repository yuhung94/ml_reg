# HVAC 特徵消融實驗

日期：2026-12-04；狀態：完成。目的：在原 LightGBM 基線上比較 deadband、設定值變化和溫差歷史。

## 資料與驗證

使用 `data/raw/train.csv`，UTC 時間 2017-09-01 前訓練（1,042,656 筆，178 戶），9 月驗證（272,544 筆，200 戶）；各目標分別排除缺失標籤，驗證每目標 272,327 筆有效值。與[基線](2026-12-04-lightgbm-baseline.md)相同的切分及 11 個特徵。測試資料 `data/raw/test.csv` 僅提供測試期特徵，無目標值。時間特徵在 train、test 合併後按住戶、時間排序計算，僅使用當前與過去特徵，遇到非 30 分鐘間隔即重置；因此驗證及測試起點可使用實際可用的前期特徵。

## 新特徵與模型

- deadband：`Indoor_CoolSetpoint - Indoor_HeatSetpoint`。
- 設定值變化：冷、暖設定值各減去同戶前一筆；無連續前一筆則為缺失值。
- 滾動溫差：`Outdoor_Temperature - Indoor_CoolSetpoint` 與 `Indoor_HeatSetpoint - Outdoor_Temperature` 各自的 2、4 小時滾動平均，包含目前時間點，分別最多 4、8 筆，至少一筆非缺失值。
- 單組比較各只增加該組特徵；all 增加全部 7 個特徵。原有特徵及缺失處理詳見基線紀錄。

每目標獨立 LightGBM `regression_l1`，`n_estimators=300`、`learning_rate=0.05`、`num_leaves=31`、`random_state=42`、`n_jobs=4`、`verbosity=-1`；其餘預設。LightGBM 4.6.0、pandas 2.2.3、NumPy 2.1.3。無 early stopping。耗能預測截斷至非負。

## 執行與結果

```bash
~/myenv/bin/python src/hvac_features_experiment.py
~/myenv/bin/python src/hvac_features_experiment.py --submit all
```

每欄為原始單位 MAE，總分權重依序為 0.4、0.2、0.2、0.2。

| 特徵組 | 室溫 | 冷氣 | 暖氣 | 風扇 | 加權 MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 基線 | 1.19424 | 3.35920 | 0.08767 | 4.13928 | 1.99492 |
| deadband | 1.19227 | 3.36829 | 0.08848 | 4.11061 | 1.99038 |
| 設定值變化 | 1.18113 | 3.33418 | 0.08780 | 4.06507 | 1.96986 |
| 滾動溫差 | 1.12888 | 3.31892 | 0.08806 | 4.07318 | 1.94758 |
| 全部 | 1.12093 | 3.25575 | 0.08807 | 4.07528 | 1.93219 |

全部特徵於此驗證最佳，較基線降低 0.06273。使用全部訓練資料重訓後，輸出 `submissions/lightgbm_hvac_all.csv`；檢查 ID 唯一、合併後筆數、有限值與耗能非負。未提交 Kaggle，leaderboard 分數未知。

限制：單一 9 月驗證無法代表 Q4 冬季或較冷溫度，超參數未調整；全組合改善不保證每組對其他組合皆有額外貢獻。資料逐戶不連續處採重置，未知的目標值未用作特徵。
