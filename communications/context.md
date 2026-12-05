# 工作紀錄總覽

此文件索引使用者要求 agent 執行的實驗、分析與相關研究。詳細紀錄依主題存放於本目錄的子目錄中。

| 日期 | 工作與目的 | 狀態 | 主要結果 | 詳細紀錄 |
| --- | --- | --- | --- | --- |
| 2026-12-04 | 初始資料探索分析（EDA）與指標對齊 | 完成 | train 為階梯式加入（67% 住戶缺 Q1 冬季、24.3% test 低於單戶訓練最低溫）、1,936 筆目標缺失、耗能高度零膨脹；對齊 Weighted MAE 確認 L1 建模與 CV 方向 | [2026-12-04-initial-eda.md](eda/2026-12-04-initial-eda.md) |
| 2026-12-04 | 完整 EDA 報告撰寫 | 完成 | 彙整六大面向完整統計表、跨季 OOD 分析與 Weighted MAE 建模路線圖 | [eda_report.md](eda/eda_report.md) |
| 2026-12-04 | 補充 EDA 視覺化圖表（繁體中文） | 完成 | 以 `src/eda_plots.py` 產出 9 張高解析度 PNG 圖表（含 3 戶代表性 7 日時序曲線）並嵌入報告 | [eda_report.md](eda/eda_report.md) |
| 2026-12-04 | 互動式 HTML EDA 報告生成 | 完成 | 以 `src/build_eda_html.py` 產出含 12 組 Plotly 互動圖表（含第 10 節開關狀態、死區與溫差動態）、側邊導覽與頁籤切換器之獨立 HTML 報告 | [eda_report.html](eda/eda_report.html) |
| 2026-12-04 | 室內溫度與 HVAC 耗能預測方法文獻調查 | 完成 | GBDT 是值得優先驗證的基線；文獻任務與本競賽的測試期資訊不同，無法直接判定 SOTA | [文獻調查](research/2026-12-04-hvac-methods.md) |
| 2026-12-04 | 中位數與 LightGBM 時間切分基線 | 部分完成 | 9 月加權 MAE 分別為 3.6716 與 1.9949；使用者回報 leaderboard 2.15367；後續方法比較待執行 | [實驗紀錄](experiments/2026-12-04-lightgbm-baseline.md) |
| 2026-12-04 | HVAC 開關狀態、Deadband 與溫差動態分析 | 完成 | 推翻 `both_on` 來自死區交叉直覺（99.1% 在 `deadband>0`、95.3% 為 Setpoint 切換瞬間）；驗證溫差+4h滑動平均與 Setpoint 階躍強烈驅動開關與耗能 | [2026-12-04-hvac-regime-and-temp-gap.md](eda/2026-12-04-hvac-regime-and-temp-gap.md) |
| 2026-12-04 | 多視角 CV 框架建置與基準／`dayofyear`／Early Stopping 評測 | 完成 | `hvac_all` View A/B/C 皆勝過基線；實測 LB 穩定下降：`baseline` `2.15367` → `hvac_all` `2.11229` → `viewA_5fold` `2.10638` → `viewA_5fold_es` `2.10320` | [2026-12-04-multiview-cv-benchmark.md](experiments/2026-12-04-multiview-cv-benchmark.md) |
| 2026-12-04 | 住戶室外氣象關聯性、氣候分群與補空缺驗證 | 完成 | 53% 住戶有 `corr>=0.995` 近鄰、99.3% 缺 Q1 戶在 `corr>=0.90` 內找得到有 Q1 鄰居；分成 8 個氣候區且各區皆含 Q1 戶；實測鄰居溫度重建 9 月 MAE `1.175°F` | [2026-12-04-household-regions-and-imputation.md](eda/2026-12-04-household-regions-and-imputation.md) |
| 2026-12-04 | 特徵工程 v2 消融與 Target-Aware Early Stopping | 完成 | `all_v2` 搭配 Target-Aware ES 將 View A 壓至 `1.58102`（室溫 `0.91227`）、View C 壓至 `1.81426`，並修正冷氣早停過低問題；使用者回報 **LB `1.93369`**（大幅降 `-0.16951`） | [2026-12-04-fe-v2-and-target-aware-es.md](experiments/2026-12-04-fe-v2-and-target-aware-es.md) |
| 2026-12-05 | View A 氣候區分層 5-Fold 切分對照（鎖定 `all_v2`） | 完成 | 在相同 63 特徵與 TAES 下，8 氣候區分層將 5 折標準差由 `0.255` 降至 `0.144–0.172`；`region_load_viewA` Pooled MAE 達 **`1.57775`**（消除 `heating` `31` 樹早停崩潰），Kaggle **LB 降至 `1.91667`**（較同特徵原版 `1.93369` 再降 `-0.01702`） | [2026-12-05-viewa-stratified-split-comparison.md](experiments/2026-12-05-viewa-stratified-split-comparison.md) |
| 2026-12-05 | FE v3（氣象補缺、去偏住戶畫像、氣候空間、`dayofyear`）與正則化多機 TAES | 完成 | 加入 `col0.8/sub0.8` 並於 `ws1`–`ws6` 完成 7 組新 TAES：`v3_q4_doy_reg` View A `1.56116`（LB `1.90012`）；移除單調 `dayofyear` 之 `v2_nodoy_reg`（CV `1.57458`）實測 **LB `1.84887`**（再降 `-0.05125`），`v3_clim_q4_nodoy_reg`（CV `1.57596`）實測 **LB `1.84985`**，鎖定 `v2_nodoy_reg` 作為 P1 底座 | [2026-12-05-fe-v3-ablation-and-taes.md](experiments/2026-12-05-fe-v3-ablation-and-taes.md) |
| 2026-12-05 | P1：Two-Stage OOF 目標間物理耦合串接（基於 `v2_nodoy_reg`） | 完成 | `p1_calib_core_col07`（校準 Stage 1 + `core` 耦合 + `col0.7`）使 **4/4 目標在 View A 與 View C 雙雙改善**：View A 暴降至 **`1.50558`**（**`-0.06900`**，`fan` `-0.205`、`heat` `-0.082`、`cool` `-0.051`），View C 降至 **`1.77204`**；已產出提交檔待測 LB | [2026-12-05-p1-two-stage-oof.md](experiments/2026-12-05-p1-two-stage-oof.md) |
| 2026-12-05 | 後續優化路線圖（Future Plan） | 進行中（P0–P1 完成，下一步 P2） | 規劃 P0–P4 五階段路線；P0（LB `1.84887`）與 P1（View A `1.50558`）已完成，準備進入 P2 低溫外推與時序 NN | [future_plan.md](future_plan.md) |
| 2026-12-05 | 模型誤差多維度診斷、視覺化分析與缺項總體檢 | 完成 | 產出 6 張繁中診斷圖表與 4 項定量缺項審計：P1 將 View A 推至 `1.50568`（主因風扇 `-0.205`、暖氣 `-0.082`、冷氣 `-0.051`）；殘留誤差重度集中於 **風扇(`38%`)+暖氣(`31%`)**、**R3(`2.45`)／R2(`1.81`)** 與 **Top-20 戶(`57.7%`)**；揪出 **5 大缺項**：(1) `<60°F` 暖氣全面負偏 (`-1.7～-2.6`) 且 Test Q4 無 Q1 之 134 戶同區 `30–50°F` 暖氣預測較 Q1 戶低 `40.7%`，急需無洩漏 Q2–Q3 目標先驗（如 `q23_fan_when_off` 相關 `0.921`、`q23_in_minus_hsp` 與室溫殘差相關 `-0.459`）與 P4；(2) P2 低溫密度比加權與外推模型；(3) 零膨脹誤報佔 `14–28%`、`tau` 歸零＋`fan<=30` 可雙視角各降 ~`0.015–0.019`；(4) `torch`/`catboost`/`xgboost` 尚未安裝 | [2026-12-05-model-error-diagnosis.md](analysis/2026-12-05-model-error-diagnosis.md) |
| 2026-12-04 | LightGBM HVAC 特徵消融 | 完成 | deadband、設定值變化與滾動溫差全部加入時，9 月加權 MAE 由 1.99492 降至 1.93219 | [實驗紀錄](experiments/2026-12-04-hvac-feature-ablation.md) |
| 2026-12-04 | HVAC 分箱規則與室溫差分 | 完成初步比較 | 規則歸零及兩種室溫差分在 9 月均未優於直接模型；耗能差分未測 | [實驗紀錄](experiments/2026-12-04-regime-difference.md) |
