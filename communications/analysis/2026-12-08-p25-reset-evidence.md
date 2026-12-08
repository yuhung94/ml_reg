# P2.5 週期重置的現有證據

- 日期：2026-12-08；目的：解釋週期特徵及評估現有證據，未訓練新模型。
- 資料來源：`results/honest_reeval/stage23_compare.json` 與 `p25_p3_compare.json` 的 inner 版，及 `communications/experiments/2026-12-06-p25-episode-cycle-reset-trajectory.md` 已紀錄的舊版分桶與 Kaggle Public LB。來源訓練集為 2017 Jan–Sep 200 戶，View A 冬季跨戶 5 折、View C 1–8 月訓練測 9 月；LB 來自 Q4 測試標籤，細節見原實驗及重評紀錄。
- 前處理、所有模型特徵、超參數和訓練命令沿用原實驗紀錄；此次僅讀取既有聚合結果，沒有新增特徵、切分、訓練或調參。評分 WMAE 權重為室溫 0.4、其餘各 0.2；每目標比較用 MAE。繪圖命令：`MPLCONFIGDIR=/tmp/p25-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python src/plot_p25_reset_analysis.py`，輸出 `results/p25_reset_analysis/p25_reset_evidence.png`。
- 特徵 E1 11 欄記錄排程／設定點段落長度、位置、溫差跳變與段內累積室外溫差；E2/E3 各 8 欄記錄冷／暖預測 active 段的位置、累積和平均預測能量、起始負載差與前一步預測；E4 8 欄記錄 inactive 段長度、前一模式、起始溫度與漂移及上一滑行段。詳見原實驗 3.2 節與 `src/p25_episode_trajectory.py`。
- inner 重評 Stage 3 → P2.5 Direct：View A 1.37460 → 1.34075；View C 1.68851 → 1.67679。四目標在兩視角皆降低；模型選擇仍複用 OOF。
- 舊版 Public LB Stage 3 Direct 1.68806 → P2.5 Direct 1.65101；P2.5 + Kalman 1.61464。舊版直接在評分 fold 早停，與 inner 是不同版本，不可混成一條嚴格消融。
- 舊版 View A 的週期分桶室溫 MAE：step0 0.90750 → 0.82538、step1–3 0.72818 → 0.62159、step4+ 0.67288 → 0.58253、sp0 0.93497 → 0.87941、inactive 1.04025 → 1.01927。各桶定義可重疊，未提供樣本數，不能視為獨立實驗或外部驗證。
- 限制：預測機率狀態機分段不等於實際設備開關，尚未量化邊界精確率／召回率、延遲及 32 步切段影響；沒有只更改 reset 的控制組，無法隔離 reset 因果效果。部分週期特徵看未來的排程、預測啟停，適用於整段測試輸入均已知的離線預測，不保證即時線上可用。未執行原始逐筆驗證或重跑訓練；不能宣稱「週期準確已被證明」。
