# 後續優化路線圖（Future Plan）

- **制定日期**：2026-12-05（最近更新：2026-12-06）
- **目前最佳成績**：
  - 鎖定基準（`master`）：P0 `v2_nodoy_reg` View A `1.57458` / View C `1.77832`（實測 **LB `1.84887`**）；P1 `p1_calib_core_col07` View A `1.50558` / View C `1.77204`。
  - **實驗分支 `exp/hvac-dag-p2` 最新推進**：
    - Stage 1 路由 `routed_core_col08`：View A **`1.55729`** / View C **`1.77140`**
    - Stage 2A/2B (`s2_champion_oof.npz`)：View A **`1.43421`** / View C **`1.69976`**
    - **Stage 3 All-4 Champion Direct**：View A **`1.35608`** / View C **`1.65907`**（+Kalman **`1.64682`**）— 已實測 **Kaggle Public LB `1.68806`**（較 `1.84887` 暴降 **`-0.16081`**）
    - **P2.5 Episode / Cycle-Reset Champion**：View A **`1.32790`** / View C Direct **`1.64680`** / View C + Kalman(`λ=0.25`) **`1.63682`**（四目標全數雙視角淨勝；已實測 Kaggle Public LB：**Direct `1.65101`**、**Kalman `1.61464`**，較 Stage 3 Direct `1.68806` 再降 **`-0.07342`**）。
  - **Kaggle Leaderboard 推進軌跡**：
    1. `lightgbm_baseline.csv`（11 特徵、9 月驗證）：**`2.15367`**
    2. `lightgbm_hvac_all.csv`（18 特徵、全量 300 樹）：**`2.11229`**（`-0.04138`）
    3. `lightgbm_hvac_all_viewA_5fold.csv`（18 特徵、View A 5-Fold 300 樹）：**`2.10638`**（`-0.00591`）
    4. `lightgbm_hvac_all_viewA_5fold_es.csv`（18 特徵、View A 5-Fold ES）：**`2.10320`**（`-0.00318`）
    5. `lightgbm_all_v2_viewA_5fold_taes.csv`（63 特徵、View A 5-Fold Target-Aware ES）：**`1.93369`**（`-0.16951`）
    6. `lightgbm_all_v2_region_load_5fold_taes.csv`（P0 氣候區+負載分層 5-Fold CV）：**`1.91667`**（`-0.01702`）
    7. `lightgbm_v3_q4_doy_reg_region_load_5fold_taes.csv`（P0 FE v3 補缺+Q4畫像+正則化，含 `doy`）：**`1.90012`**（`-0.01655`）
    8. `lightgbm_v2_nodoy_reg_region_load_5fold_taes.csv`（P0 去 `dayofyear` + `col0.8/sub0.8`）：**`1.84887`**（**`-0.05125`**）
    9. `lightgbm_v3_clim_q4_nodoy_reg_region_load_5fold_taes.csv`（P0 完整 FE v3 去 `doy`）：**`1.84985`**（留作 P4 多樣性候選）
    10. `lightgbm_dag_p2_stage3_champion_direct.csv`（Stage 3 DAG-A + P2 Huber `linear_tree` + 無 ID 暖氣閘門 + 風扇物理殘差雙峰 `0.25m`）：**`1.68806`**（**`-0.16081`**）
    11. `lightgbm_dag_p25_episode_champion_direct.csv`（P2.5 Episode-Reset L1+L2 `hard_ep_reset` Direct，Ref `59417613`）：**`1.65101`**（**`-0.03705`**）
    12. **`lightgbm_dag_p25_episode_champion_kalman.csv`**（P2.5 Episode-Reset + Kalman Anchor `λ=0.25`，Ref `59417617`）：**`1.61464`**（較 P2.5 Direct 再降 **`-0.03637`**、累計 **`-0.53903` / `-25.0%`**）

---

## 本機運算與基準備忘

- **硬體環境**：
  - 工作站叢集 `ws1`–`ws6`（皆為 Dual Intel Xeon Platinum 8352V，144 logical CPUs / 755 GiB RAM，`@student nproc = 2048` threads），可透過 `ssh` + `rsync` 平行執行，每機單進程以 `OMP_NUM_THREADS=72 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 --n-jobs 72` 跑完整 5-Fold TAES 約 `7–9 分鐘`。
  - 原先本機開發機為 Apple M3（4 P-core + 4 E-core）。
- **提速預設**：所有數值特徵維持 `float32`、LightGBM 開啟 `force_col_wise=True`，`.venv/bin/python`（LightGBM 4.6.0 / Python 3.12.16）。
- **既有架構重點程式**：
  - [src/fe_v2_experiment.py](../src/fe_v2_experiment.py)（v2 特徵與 TAES 訓練）
  - [src/cv_stratified.py](../src/cv_stratified.py)（8 氣候區、`region_load_viewA` 分層 5-Fold、2D MDS 與氣象補缺）
  - [src/fe_v3_experiment.py](../src/fe_v3_experiment.py)（FE v3 消融與正則化多機 TAES）
  - [src/cv_eval.py](../src/cv_eval.py)（三視角驗證基礎模組）

---

## 分階段優化計畫（P0 → P4）

### ✅ P0｜CV 穩定化、氣象補缺與特徵精煉（已完成，LB `1.93369 → 1.84887`）

- [x] **升級「氣候區＋耗能強度分層」5-Fold Q1 OOD CV (`region_load_viewA`)**：5 折標準差由 `0.255` 降至 `0.172`，消除 `heating` `31` 樹早停崩潰，LB 實測由 `1.93369` 降至 **`1.91667`**。
- [x] **正則化與去偏 Q4 住戶畫像 (`colsample_bytree=0.8, subsample=0.8, subsample_freq=1`)**：修正預設 LightGBM 高方差分裂，View C 降至 `1.758–1.768`，`v3_q4_doy_reg` 將 View A 壓至 `1.56116`、LB 降至 **`1.90012`**。
- [x] **移除單調 `dayofyear`（`--no-doy`）決定性驗證**：確認訓練期 `dayofyear <= 273` 在 10–12 月測試期造成 `+0.33°F` 暖偏差，停用 `dayofyear` 的 `v2_nodoy_reg`（62 特徵）將 LB 大幅推低至 **`1.84887`**（`-0.05125`），鎖定作為 P1 統一底座；`v3_clim_q4_nodoy_reg`（`1.84985`，各折最穩且冷暖較準）留作 P3 多樣性融合候選。

---

### ✅ P1｜Two-Stage 目標間物理耦合串接（已完成，View A `1.57458 → 1.50558`）

- [x] **零洩漏 Stage 1 OOF + 雙視角嚴格驗證**（[P1 實驗紀錄](experiments/2026-12-05-p1-two-stage-oof.md)）：
  - 對比 `s1_group5`（整戶全期抽離 `2.72903`）與 `s1_calib`（Q1 跨戶 5-Fold `1.59955` ＋ Q2–Q3 LOMO `1.73110`，與全 200 戶皆見過訓練集之 Test Q4 一致）。
  - 在 `p1_calib_core_col07`（`core` 即時物理耦合＋`colsample=0.7`）下，**全 4 個目標在 `region_load_viewA` 與 View C 雙雙改善**：View A 由 `1.57458` 暴降至 **`1.50558`**（**`-0.06900`**，其中 `fan_energy` `-0.20498`、`heating` `-0.08196`、`cooling` `-0.05133`），View C 降至 **`1.77204`**（`-0.00628`）；已產出 `submissions/lightgbm_p1_all4_v2_nodoy_reg_5fold_taes.csv` 待測 LB。

---

### 🔄 P2｜對抗 Q4 低溫偏移與 `-17°F` 極端外推短板（Stage 2 已整合部分並持續接續 Stage 3 / P2.5 / P3）

- **問題**：Test Q4 均溫 `52.03°F`、最低溫 `-17°F`（Train 最低僅 `2°F`、且 70% 訓練樣本在暖季）；樹模型在超出訓練葉節點範圍時無法外推，會直接拉平暖氣預測。
- **兩條互補路線**：
  1. **氣候樣本權重（Density Ratio Importance Weighting）**：依 `P_test(Outdoor_Temp) / P_train(Outdoor_Temp)`（裁切至合理區間如 `[0.3, 3.0]`）加權訓練樣本，引導樹模型把分裂點多配置在 `20–55°F` 區間，觀察在 View A（冷季）與 View C（暖季）的權衡表現（`s2_daga_dr_med` 已在 Stage 2B 室溫以 `20%` 融入展現雙視角淨勝）。
  2. **導入線性外推模型／殘差模型**：
     - 測試 LightGBM `linear_tree=True`（葉節點線性回歸可沿溫差外推 — Stage 2 已實證須搭配非零 Hessian 之 `objective="huber"`，`lt_huber_nohh` 與 `L1` 融合大幅改善 `<25°F` 暖氣外推）。
     - 測試 **1D-CNN / GRU 時序神經網路**（直接輸入過去 48 步 + 未來外生氣象/排程序列，L1 Loss 訓練），專攻樹模型在低溫外推與平滑時序慣性的弱點。

---

### ✅ P2.5｜週期重置型軌跡建模（Episode / Cycle-Reset Trajectory Rollout — 已完成，View A `1.32790` / View C Kalman `1.63682`）

- [x] **核心直覺與無洩漏實作**（[P2.5 實驗紀錄](experiments/2026-12-06-p25-episode-cycle-reset-trajectory.md)、[src/p25_episode_trajectory.py](../src/p25_episode_trajectory.py)）：
  - **為何採 Episode 尺度**：先前全月無重置 AR Rollout 曾於 View C 累積漂移（`1.246°F`），而真實 HVAC 運轉屬離散開關週期（Pulldown / 維持 / 預熱）。於 `Schedule`／設定點切換與主動開機起點重置狀態錨點、並在單輪週期內做短程閉環耦合遞迴（上限 32 步 = 16h），同時吃到前步動態、又徹底避免跨期累積漂移。
  - **Layer 1（35 個無洩漏週期特徵 `E1–E4`）**：排程/設定點跳變時鐘與累計外溫負荷 (`E1`)、Stage 1 遲滯製冷週期與負荷債 (`E2`)、對稱無 ID 機率 `s1_p_heat_nohh` 驅動製熱週期 (`E3`)、未開機滑行散熱漂移與前輪漂移傳承 (`E4`)。單用 Layer 1 即將 View A `p25_in_ep_dr_med` 降至 `0.84429`，雙視角上游推進至 `in 0.84494 / 0.96232`, `cool 0.43480 / 2.78324`, `heat 2.08342 / 0.08460`。
  - **Layer 2（封閉迴路 32 步耦合滾動）**：實證 `hard_ep_reset`（僅於主動週期內耦合 `(T, C, H, F)`、滑行段交還 Direct）完勝跨滑行連續滾動 `float_cont_ep_reset`（保護暖季 View C 不漂移），大幅砍低開機起點 `step0` 室溫（`0.9075 → 0.8254°F`）與 `step1_3`（`0.7282 → 0.6216°F`）誤差；**四目標全數同時雙視角淨勝 Stage 3 Champion**（View A **`1.32790 [-0.02818]`** / View C Direct **`1.64680 [-0.01227]`** / View C + Kalman **`1.63682 [-0.01000]`**），且 Audit B `30–50°F` 暖氣對稱性收斂改善至 `-42.00%`；已驗證匯出 `Direct` 與 `Kalman` 兩版提交檔。

---

## P2.5 後續優化路線圖（已依使用者指示將跨家族 Ensemble 移至 Pseudo-Label 之後）

### P3（移至 Ensemble 之前）｜134 戶冷季對稱性補齊＋Curriculum Pseudo-Labeling（半監督自訓）

- **為何排在 P2.5 後、壓軸 Ensemble 前**：讓未見過 Q1 冬季的 `134` 戶先在單一強底座上學到物理一致的 Q4 低溫響應，再交由壓軸 **P4 多家族異質模型（CatBoost / XGBoost / 時序 NN）**於同一個強化資料池上全面重新訓練並融合，使壓軸 Ensemble 一次吃滿偽標籤與全部工程特徵的最後紅利。
- **冷季對稱性先置補強（Pseudo-Label 前清理殘餘 `-42%` 偏差）**：
  - 系統對比 **無 `household_id` 與「Q2–Q3 對稱化設定點／氣候鄰居特徵」** 在 P2.5 暖氣／風扇底座的 Audit B 收斂效果，確保進入偽標籤的 Teacher 本身已將 134 戶冷季低估降至最低。
- **Teacher 委員會與防確認偏誤（Anti-Confirmation-Bias）無洩漏把關機制**：
  1. **內部多樣性 LightGBM 委員會算不確定度**：結合多種結構差異之 LightGBM 模型（標準 L1 + Huber `linear_tree` + 密度比加權 `dr_med` + Episode Closed-Loop Rollout + Kalman Anchor）對 Test Q4 產出預測均值 `ŷ_Q4` 與預測標準差 `std_Q4`（度量對 134 戶在低溫段的不確定度）。
  2. **本地強制無洩漏模擬驗證（硬性過關門檻）**：在 View A 每一折中，刻意將該折驗證的約 `13` 戶 Q1 資料視為「無標籤冬季資料」，僅用該折訓練集訓練 Teacher 產生該 13 戶之 Q1 偽標籤、再訓練 Student；**只有同時滿足：(a) 該折 13 戶真實 Q1 MAE 確實勝過 Teacher 本身（證實無確認偏誤放大）、(b) View C 9 月不退步、(c) Audit B `30–50°F` 偏差持續改善**，才正式將 Test Q4 偽標籤納入定案資料池。
  3. **安全備案（Fallback Policy）**：由於目前僅有單一 LightGBM 家族，若 View A 遮蔽驗證顯示單家族偽標籤仍有確認偏誤（無法打敗 Teacher），立即啟動備案：**暫緩納入偽標籤，先進 CatBoost / XGBoost 補齊跨家族異質投票生成多家族偽標籤，再完成 P3 與壓軸 P4**。
- **課程學習（Two-Stage Curriculum + Noisy Student 正則化）**：
  - **Stage 3-A（高信心冷季建立期）**：優先納入 `std_Q4` 最低之高信心子集（搭配 `sample_weight ∈ [0.2, 0.35]`）對齊 134 戶 Q4 溫區響應；
  - **Stage 3-B（全量不確定度反比＋強正則化 Student）**：依 `1 / (1 + α·std)` 反比加權並加強 Noisy Student 隨機擾動（`colsample_bytree=0.7`, `subsample=0.8`）。

---

### P4（壓軸最終階段）｜跨家族異質模型、Episode 序列神經網路與終極 Ensemble＋後處理

- **為何放在最後**：`CatBoost`、`XGBoost` 與 `PyTorch 1D-CNN/GRU` 皆能一次直接訓練於定案的 P2.5（Episode-Reset 特徵／滾動狀態）＋（通過 P3 把關之）對稱化/Pseudo-Label 資料底座上，避免每換一層工程就重複重訓四套家族，且真正壓搾出結構完全正交的模型互補性：
  1. **安裝異質套件並建構四大模型家族**（均嚴格走過 View A 5-Fold + View C 雙視角 OOF 管線）：
     - **LightGBM 家族**：已精煉之 P2.5 Champion（含 Huber `linear_tree` + `dr_med` + Episode-Reset）。
     - **CatBoost (`loss_function='MAE'`)**：針對類別特徵 `household_id` / `Schedule` 與高階交互分裂進行對稱樹建模。
     - **XGBoost (`objective='reg:absoluteerror'`)**：Depth-wise 生長策略與 LightGBM leaf-wise / `linear_tree` 互補。
     - **PyTorch 時序神經網路（1D-CNN / Bi-GRU Episode Seq2Seq，L1 Loss）**：直接吃每個 Episode 與前後 `48` 步滑動窗口之外生氣象＋排程序列，天然學習建物 RC 散熱與連續外推，重點攻克樹模型尚未解決的 **`inactive` 滑行期室溫（`1.02–1.22°F`）** 與 **`< 2°F` 離散訓練外推**。
  2. **分目標 L1 最佳化非負融合（Per-Target Meta-Ensembling）**：
     - 於一致之 View A + View C OOF 上透過 `min Σ |y_k - Σ_m α_{k,m} ŷ_{k,m}|`（非負 simplex 約束）為 `indoor_temperature`、`cooling_energy`、`heating_energy`、`fan_energy` 分別求取跨家族最佳權重。
  3. **終極物理解碼、後處理與 Kalman Anchor 定版**：
     - 跨家族平均後重新精調：耗能極小值歸零門檻 `τ_cool / τ_heat` 與 Stage 3 雙峰邊界分類器門檻（`p_pos`, `p_sat30`）＋`0.25` 分鐘刻度對齊；
     - 在最佳跨家族融合 `indoor_temperature` 預測上，重新校準並疊加 **Kalman Anchor（`Sep 30 23:30` 真實室溫銜接 Q4）** 產出最終提交檔。
