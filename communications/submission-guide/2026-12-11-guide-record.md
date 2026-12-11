# 兩份建議最終提交的互動倒推導覽

- 日期：2026-12-11。目的：依使用者需求，以 submission → 四個預測目標 → 後處理 → 模型融合 → 各模型 → 特徵及原始資料的樹狀結構，白話說明兩份建議最終提交。
- 產出：[互動導覽](index.html)，獨立 HTML，可直接以瀏覽器開啟；來源連結需保留專案目錄結構。主選為 `p4_zero_thr_kal_lam015_w100.csv`（Public Weighted MAE 1.57172），保險為 `p4_zero_thr.csv`（1.58116）；最終勾選狀態和 Private 分數未確認。
- 資料來源與範圍：`communications/context.md`、[Kalman 實驗](../experiments/2026-12-11-indoor-probe-kalman-lambda.md)、[P4 實驗](../experiments/2026-12-06-p4-cross-family-ensemble.md)、[後處理實驗](../experiments/2026-12-10-postprocess-refit-av.md)、`src/kalman_lambda.py`、`src/postprocess_zero.py`、`src/p4_ensemble.py`、`src/p4_features.py`、`src/p25_episode_trajectory.py` 與 `src/dag_p2_stage3_fan.py`。週期與風扇特徵組欄名由程式 AST 擷取；顯示為特徵組，非每個模型的完整欄位清單。模型、明確設定與其餘預設、前處理、驗證與評分見網頁和連結原紀錄；未重新訓練或更改任何提交。
- 執行與驗證：Linux，Python 3 靜態解析欄位清單，Node 執行 `/tmp/ml-reg-guide-check.js` 模擬測試兩提交切換、四個目標分支、七組欄位及來源連結；全部通過。沒有執行新的資料前處理、實驗切分或模型評分。瀏覽器視覺驗證未執行；Private 與實際 Kaggle 選擇不由現存紀錄推定。
