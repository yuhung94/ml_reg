# 後續優化路線圖（Future Plan）

- **制定日期**：2026-12-05（最近更新：2026-12-06）

## 視覺化路線圖總覽

![HVAC 競賽優化路線圖（P0 → P5）](figures/future_plan_roadmap.png)

<sub>圖表由 [src/plot_roadmap.py](../src/plot_roadmap.py) 自動產生，整理 P0–P3 已落地工作、P3 Wave 3 退回決策，以及後續 P4 / P5 主軸與實測 Public LB 推進軌跡。</sub>

- **目前最佳成績**：
  - 鎖定基準（`master`）：P0 `v2_nodoy_reg` View A `1.57458` / View C `1.77832`（實測 **LB `1.84887`**）；P1 `p1_calib_core_col07` View A `1.50558` / View C `1.77204`。
  - **實驗分支 `exp/hvac-dag-p2` 最新推進**：
    - Stage 1 路由 `routed_core_col08`：View A **`1.55729`** / View C **`1.77140`**
    - Stage 2A/2B (`s2_champion_oof.npz`)：View A **`1.43421`** / View C **`1.69976`**
    - **Stage 3 All-4 Champion Direct**：View A **`1.35608`** / View C **`1.65907`**（+Kalman **`1.64682`**）— 已實測 **Kaggle Public LB `1.68806`**（較 `1.84887` 暴降 **`-0.16081`**）
    - **P2.5 Episode / Cycle-Reset Champion**：View A **`1.32790`** / View C Direct **`1.64680`** / View C + Kalman(`λ=0.25`) **`1.63682`**（實測 **Direct `1.65101`**、**Kalman `1.61464`**）。
    - **P3 Kalman v2 + Cold-Season Symmetry Champion（無單家族 pseudo）**：View A **`1.31593`** / `VA_SM` **`1.39942`** / View C **`1.63430`**（Audit B `heating` 落差由 `-42.00%` 砍半至 `-21.31%`、`fan` `-8.80% → -4.48%`；已實測 **Kaggle Public LB `1.59451`**，Ref `59429454`，較 P2.5 Kalman 再降 **`-0.02013` 正式突破 `1.60`**）。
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
    12. `lightgbm_dag_p25_episode_champion_kalman.csv`（P2.5 Episode-Reset + Kalman Anchor `λ=0.25`，Ref `59417617`）：**`1.61464`**（較 P2.5 Direct 再降 **`-0.03637`**）
    13. **`lightgbm_p3_kalman_champion.csv`**（P3 Wave 1–2 Kalman v2 + EB 冷季對稱 + Refreshed Fan，Ref `59429454`）：**`1.59451`**（較 P2.5 Kalman 再降 **`-0.02013`**、累計較初期基線 `2.15367` 下降 **`-0.55916` / `-26.0%`**）

---

## 本機運算與基準備忘

- **硬體環境**：
  - 工作站叢集 `ws1`–`ws10`（全 10 台皆可 SSH 連線、無 GPU、每台 **Dual Intel Xeon Platinum 8352V @ 2.10GHz = 144 logical CPUs / 755 GiB RAM**，合計 `1,440` 邏輯核心；`ulimit -u` / `@student nproc = 2048` 為**單機 OS 使用者總執行緒/行程上限**，非可用 CPU 核心數）。
  - 單機應依 `uptime` 負載控管於 **`OMP_NUM_THREADS=36..72 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`**（避免在單台塞近 2000 threads 造成搶核或 `EAGAIN`），改以跨機水平平行擴展（滿載 `--n-jobs 72` 跑完整 5-Fold TAES 約 `7–9 分鐘`）。
  - **節點就緒度與空間**：`ws1`–`ws6` 已備妥 `/var/tmp/b13902103/ml_reg/.venv` 與 `data/raw/`（`/var/tmp` 剩餘空間：`ws1` `17G`、`ws2`–`ws6` `43–57G`）；`ws7`–`ws10` 目前通常極閒置且 `ws10` 擁有 **`2.6T` 可用空間**（`/var/tmp` `7.5T`），惟尚未佈署 `ml_reg/.venv` 與 `data/raw/`，啟用前須先以 `rsync`／虛擬環境同步（`ws2` 之 `scratch/` 不跨機共享）。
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

## P3 實證總結與 P4 / P5 更新路線（先跨家族 Ensemble，再考量 Pseudo-Label）

### ✅ P3｜Kalman v2 升級 ＋ 134 戶冷季對稱性補齊 ＋ 單家族 Pseudo-Label 把關（Wave 1–2 完成、Wave 3 觸發安全備案退回；LB `1.61464 → 1.59451`）

- [x] **Wave 1A–2（`Kalman v2 + SymHeat EB + Refreshed Fan`，[P3 實驗紀錄](experiments/2026-12-06-p3-kalman-v2-symmetry-and-pseudo-gate.md)、[src/p3_kalman_symmetry_pseudo.py](../src/p3_kalman_symmetry_pseudo.py)）**：
  - 建置 **`VA_SM`（View A-SummerMask，移除 `val_hh` 1–5 月模擬 89 戶 Jun–Sep 住戶）**與 `76` 欄嚴格對稱矩陣 `make_symmetric_nohh_df`（移除 `household_id`、`10` 個指紋與 `55` 戶單戶 `custom_*` 排程）；
  - `Kalman v2` (`kal_blend_p25ep w30@0.30`) 將室溫推進至 **`0.78504 / 0.80656 (VA_SM) / 0.93696`**；`s1_heat_nohh_pure` ＋ `EB_K150_tau40`（依正暖氣曝光數 `N_hpos/(N_hpos+150)` 動態切換 `with_hh`/`nohh`）砍半 Test Q4 `30–50°F` 暖氣偏差（`-42.00% → -21.31%`）且大降 `VA_SM` `-0.07842`（`2.28441`）；搭配 `p3_mix50_roll` 刷新風扇後，達成 **`VA 1.31593 / VA_SM 1.39942 / VC 1.63430`**，Kaggle **Public LB 實測 `1.59451`**（再降 `-0.02013`）。
- [x] **Wave 3（單家族 Pseudo-Label 把關實測 → 確認失效並啟動備案）**：
  - `cooling_energy`（8/8 退化 `VASM` / `VC`）與 `fan_energy`（8/8 全面退化，`VASM +0.103..+0.253`）遭 Gate 3 駁回；`heating_energy` 雖表面微降 `VA/VC`，但 `with_hh` Student 在 `VASM` 嚴重回退 `+0.05137`（純 Student `+0.153..+0.166`），已將 Gate 3 收緊為禁止 `VASM > +0.002` 並加入 `--ignore-pseudo` 防呆；`indoor_temperature` 依使用者同意提前停跑（並記取 `110` 模型 / `83,028` 樹過度展開教訓）。依 Fallback Policy 正式棄用單家族 pseudo-label，將資源直接轉向 **P4 跨家族架構多樣性**。

---

### 🔄 P4（當前主軸）｜精簡版跨家族異質模型與 Per-Target Ensemble（CatBoost + XGBoost + PyTorch）

- **為何先 Ensemble 再決定 P5 Pseudo-Label**：單一家族自我貼標只會複製軸對齊切分的偏誤且委員會 `std` 缺乏鑑別力；先導入異質架構產生正交誤差與真正有意義的跨家族分歧度，既可立即吃下 Ensemble 紅利，也是未來做跨家族蒸餾的必要前提。
- **P4 嚴格精簡開發紀律（避免重演 110 模型掃描）**：
  1. 每個新家族**只先用單一乾淨配置**跑完 `View A` / `VA_SM` / `View C` 驗證（不在探索 Gate 內嵌多組超參數或權重網格）；
  2. 所有上游 OOF、特征視圖與已訓練 checkpoint 明確快取重用；
  3. 目標依序建立三大異質家族：
     - **LightGBM 底座**：鎖定已實證的 P3 `VA 1.31593 / VC 1.63430 / LB 1.59451`。
     - **CatBoost (`loss_function='MAE'`)**：對稱樹原生處理 `Schedule` / `climate_region` 與對稱冷季邊界。
     - **XGBoost (`objective='reg:absoluteerror'`)**：Depth-wise 生長與正則葉節點切分互補 leaf-wise LightGBM。
     - **PyTorch 時序神經網路（1D-CNN / GRU，L1 Loss）**：直接以連續窗口與 Episode 序列學習建物 RC 散熱與 `< 2°F` 連續外推，重點補強樹模型在 **`inactive` 滑行室溫**與極寒區的弱點。
- **分目標最佳融合與後處理**：於一致之 `View A + VA_SM + View C` OOF 上做 L1 非負 simplex 融合、重校準 Kalman Anchor 參數 `(λ_act, λ_flt)` 與風扇雙峰 `0.25m` 後處理。

---

### ⏭️ P5（P4 完成後評估）｜跨家族 Ensemble → Student Pseudo-Labeling

- 若 `P4` 跨家族 Ensemble 相較單家族有明顯誤差多樣性，才由 **P4 Cross-Family Ensemble Teacher** 產出高品質偽標籤與跨家族 `std_Q4`，只跑 **1 組精簡排程** 檢驗跨家族蒸餾紅利；
- **強制結構防護**：對 `heating_energy`（與 `fan_energy`）的 pseudo-label 僅餵給 **`nohh` 對稱模型或純時序神經網路**並保留 Empirical Bayes 路由，嚴禁直接餵給未受保護的 `with_hh` 樹模型以免重演 `VA_SM` 崩潰。
