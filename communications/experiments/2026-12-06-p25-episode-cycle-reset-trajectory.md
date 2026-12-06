# 實驗紀錄：P2.5 週期重置型軌跡建模（Episode / Cycle-Reset Trajectory Modeling）＋ Stage 3 Direct Kaggle LB `1.68806`

- **實驗日期**：2026-12-06
- **Git 分支**：`exp/hvac-dag-p2`
- **主執行程式**：[src/p25_episode_trajectory.py](../../src/p25_episode_trajectory.py)
- **前置鎖定基準**：Stage 3 All-4 Champion（[stage3_all4_champion_summary.json](file:///home/student/13/b13902103/.gemini/antigravity-cli/brain/c08e91b7-b568-46ff-8aeb-1ec22067acc8/scratch/s3_work/stage3_all4_champion_summary.json)）：
  - View A (`region_load_viewA`): **`1.35608`**（`in 0.87358`, `cool 0.43489`, `heat 2.09546`, `fan 2.50290`）
  - View C (`sep_forward`): Direct **`1.65907`** / +Kalman(`λ=0.25`) **`1.64682`**（`in 0.97981 / 0.94918`, `cool 2.79005`, `heat 0.08486`, `fan 3.46081`）

---

## 1. Stage 3 Direct Kaggle Leaderboard 實測回報

本次先將 Stage 3 All-4 Champion Direct 提交至 Kaggle 競賽 `ntu-115-1-ml-learning-tech-reg-game`：

- **提交檔**：`submissions/lightgbm_dag_p2_stage3_champion_direct.csv`（Submission Ref `59401488`）
- **Public LB 分數**：**`1.68806`**
- **進步幅度**：
  - 較先前鎖定最佳 `lightgbm_v2_nodoy_reg_region_load_5fold_taes.csv`（`1.84887`）**暴降 `-0.16081`**；
  - 較初期 LightGBM 基線（`2.15367`）累計已下降 **`-0.46561`**（降幅 `21.6%`）。
- **備註**：`59401488` 提交後 2026-12-05 UTC 當日配額用盡；次日 UTC 配額重置後（`2026-12-06 01:54 UTC`），我們將 P2.5 Direct 與 P2.5 Kalman 兩版提交並取得正式實測 Public LB：
  - **P2.5 Direct**（`submissions/lightgbm_dag_p25_episode_champion_direct.csv`, Ref `59417613`）：Public LB **`1.65101`**（較 Stage 3 Direct `1.68806` 再降 **`-0.03705`**、較 `v2_nodoy_reg` `1.84887` 降 **`-0.19786`**）。
  - **P2.5 + Kalman Anchor (`λ=0.25`)**（`submissions/lightgbm_dag_p25_episode_champion_kalman.csv`, Ref `59417617`）：Public LB **`1.61464`**（較 P2.5 Direct 再降 **`-0.03637`**、較 Stage 3 Direct 降 **`-0.07342`**、較 `v2_nodoy_reg` 降 **`-0.23423`**、較初始基線 `2.15367` 累計下降 **`-0.53903`（`-25.0%`）**），實證 View C 預判之 Direct < Kalman 與 Episode-Reset 物理改善皆完全轉換為測試集真實收益。

---

## 2. 問題診斷與物理動機（為什麼需要「週期重置軌跡建模」？）

於 [stage3_all4_champion_oof.npz](file:///home/student/13/b13902103/.gemini/antigravity-cli/brain/c08e91b7-b568-46ff-8aeb-1ec22067acc8/scratch/s3_work/stage3_all4_champion_oof.npz) 進行以 **Active Episode**（`max(s1_p_cool_on, s1_p_heat_nohh) >= 0.20` 啟動、連續 2 步 `< 0.10` 關閉、或於 `Schedule`／Setpoint 階躍事件強制切分重置）拆解誤差，發現兩大結構性訊號：

1. **週期內部的高自相關與步長動態**：
   - `indoor_temperature` 殘差在 active 週期前 4 小時（`step 1..8`）的 lag-1 自相關高達 **`0.8364`（View A）／`0.8916`（View C）**；`cooling` 達 **`0.4552 / 0.4738`**、`heating` 達 **`0.2745 / 0.4344`**、`fan` 達 **`0.3895 / 0.4951`**。
   - **跨目標前一步耦合**：週期內 `corr(err_indoor(t), err_cool(t-1)) = -0.1345`（VA）／`-0.1047`（VC），`corr(err_fan(t), err_cool(t-1)) = +0.3190`（VC）——亦即冷暖氣一旦少估或多估，下一刻室溫與風扇會跟著偏離。
2. **兩端誤差尖峰（開機點 `step0` 與未開機滑行段 `inactive`）**：
   - Stage 3 Champion 於 View A / View C 在 **`inactive` 滑行段的室溫誤差最差（`1.04025 / 1.24381°F`）**，主因模型不知道「已經關機滑行幾步、剛關機時室溫停在哪、累計了多少室外冷暖漂移」；
   - 而在開機啟動當步 **`step0`**（與剛切換排程 `sp0`），`cool`（`0.91499 / 5.79706`）、`heat`（`3.76721` VA）與 `fan`（`4.14321 / 5.38359`）皆為週期中誤差最高的一段，主因靜態預測無法把「距離上次關機前飄了多久＋本輪剛起步要補回多少負載債」帶入後續步數。

反觀我們過去測試整月無重置的 30-day AR Rollout（View C 曾漂移至 `1.246°F`），若將時間尺度切為 **單一開關運轉週期（Episode）** 並在週期起點與排程切換點 **強制重置狀態錨點**、僅做短程（最高 32 步 = 16 小時）閉環耦合遞迴，理論上可同時獲得前步真實動態遞迴與徹底免除長期累積漂移的好處。

---

## 3. 資料來源、切分防洩漏與 P2.5 兩層式架構

### 3.1 資料與無洩漏防線
- **資料來源**：`data/raw/train.csv`（`1,315,200` 列，1–9 月，200 戶）與 `data/raw/test.csv`（`883,200` 列，10–12 月 Q4）。
- **嚴格隔離原則**：
  - View A＋Test Q4 合併建立週期時鐘（使 `2017-09-30 23:30 → 2017-10-01 00:00` 排程邊界無縫銜接，但僅使用 100% 外生排程/氣象與 Stage 1 無洩漏 OOF/Test 預測，**絕不使用 `s1_fan`**）；
  - View C 嚴格僅在 `train.csv` 上建置週期特徵與訓練轉移模型，**完全不接觸 `test.csv`**；
  - **Audit B 防護（對稱暖氣機率與無 ID 轉移）**：所有加熱週期分割一律使用無住戶 ID 的對稱分類器 `s1_p_heat_nohh`；`verify` 實測 Test Q4 `30–50°F` 區間 `p_heat_nohh` Q1 (`0.4164`) vs non-Q1 (`0.4152`) 僅差 `-0.29%`，`heat_ep_active` 為 `0.6597` vs `0.7008`（`+6.22%` 來自 non-Q1 本身戶外溫低 `0.27°F` 且設溫高 `0.39°F` 之正常物理解讀，無負偏崩潰）；且閉環暖氣轉移模型 `f_H_step` 明確剔除 `household_id`。

### 3.2 第一層（Layer 1）：週期重置靜態特徵工程（共 `35` 個 `float32` 特徵）
- **`E1` 外生排程與設定點週期時鐘（11 欄）**：
  - 重置觸發 `trig_sp`：時間斷點、或 `Schedule` 改變、或 `|ΔCoolSetpoint| >= 0.5`／`|ΔHeatSetpoint| >= 0.5`。
  - `sp_step`、`sp_steps_to_next`、`sp_seg_len`、`sp_frac_pos`、`sp_csp_jump_start`、`sp_hsp_jump_start`、`sp_csp_jump_next`、`sp_hsp_jump_next`、`sp_out_delta_since_start`、`sp_cum_out_minus_csp`、`sp_cum_hsp_minus_out`（週期內累計外溫偏離度，於每次排程重置歸零）。
- **`E2` 主動製冷週期與重置累積器（8 欄，由 `s1_p_cool_on` 遲滯狀態機驅動）**：
  - `cool_ep_active`、`cool_ep_step`、`cool_ep_steps_to_end`、`cool_ep_frac_pos`、`cool_ep_cum_s1_cool_prev`（自本輪開機累計至前一步之預期製冷量，開機步為 `0`）、`cool_ep_mean_s1_cool_prev`、`cool_ep_init_debt`（開機前室溫 `s1_in(t0-1) - CoolSetpoint(t0)` 並於整輪週期記憶）、`cool_ep_prev_s1_cool`。
- **`E3` 主動製熱週期與重置累積器（8 欄，嚴格由對稱 `s1_p_heat_nohh` 驅動）**：
  - 與 `E2` 對稱建構之 `heat_ep_*` 特徵，其中 `Linear-Tree Huber` 版本依 P2 規範使用剔除共線／旗標之精簡 `10` 特徵子集（`EP_HEAT_LT_COLS`）。
- **`E4` 未開機滑行／漂移記憶（8 欄，專攻 `inactive` 誤差）**：
  - `float_ep_active`、`float_ep_step`、`float_ep_steps_to_next_on`、`float_ep_last_mode`（`+1` 前輪暖氣／`-1` 前輪冷氣）、`float_ep_start_temp_anchor`、`float_ep_cum_out_drift`、以及將剛結束的那一段漂移歷程 (`prev_float_steps`, `prev_float_cum_drift`) 帶入下一次開機的 `step0, 1, 2...`。

### 3.3 第二層（Layer 2）：封閉迴路週期重置軌跡遞迴（Vectorized Closed-Loop Episode Rollout）
- **兩組重置策略對照（最大步數 `K_max = 32` 步 = 16 小時）**：
  1. **`hard_ep_reset`**：僅於 Active HVAC Episode 內進行遞迴；每當開機起動或 `trig_sp` 或滿 32 步時，將 `(T_prev, C_prev, H_prev, F_prev, cum_C, cum_H)` 重置為 Direct 錨點（與 `cum=0`），`inactive` 期間完全保持 Direct 預測以避免暖季漂移。
  2. **`float_cont_ep_reset`**：`T_in` 跨 `inactive` 與 `active` 連續滾動（僅在 `trig_sp`／滿 32 步重置），讓滑行終點室溫自然銜接開機首步；耗能累積器 `(cum_C, cum_H)` 仍於每次開機重置為 `0`。
- **各折獨立 1-step 耦合轉移模型（每折無洩漏擬合；Q4 以 View A 5-fold 模型於每步平均）**：
  - 訓練時混合真實前置狀態與錨點並對室溫加註抗漂移噪音（`T_prev_mix = 0.5*y_in(t-1) + 0.5*anchor_in(t-1) + N(0, 0.35)`、`C_prev_mix`、`H_prev_mix` 與週期累計 `cum_C_prev / cum_H_prev`）：
  - `f_dT`（預測 `y_in(t) - T_prev_mix`，`500` 樹，`lr=0.05`, `num_leaves=31`, `col=0.7`, `sub=0.8`）；
  - `f_C_step`（於 `cool_ep_active==1` 上訓練，`450` 樹，同時吃更新後 `T_roll(t) - CoolSetpoint(t)` 與 `cum_C_prev`）；
  - `f_H_step`（於 `heat_ep_active==1` 上訓練，**剔除 `household_id`**，`450` 樹）；
  - `f_F_step`（`500` 樹，即時代入閉環更新之 `(T_roll(t), C_roll(t), H_roll(t))` 所重算之物理公式 `fan_phys_cur` 與 Stage 3 雙峰邊界閘門 `0.25m` 刻度校正）。
- **每步錨定阻尼更新**：
  - `T_roll(t) = clip((1 - λ_T)*(T_prev + f_dT) + λ_T*T_dir(t), 50, 95)`
  - `E_roll(t) = gate((1 - λ_E)*f_E_step + λ_E*E_dir(t))`
  - 掃描三組 `(λ_T, λ_E) ∈ {(0.25, 0.70), (0.45, 0.80), (0.70, 0.88)}`（僅當同時淨勝 View A 與 View C 時採用）。

---

## 4. 實驗結果與消融比較

### 4.1 總體成績演化（Stage 3 Champion → P2.5 Layer 1 → P2.5 Layer 2）

| 階段 / 模型組合 | View A 室溫 | View A 冷氣 | View A 暖氣 | View A 風扇 | **View A WMAE** | View C 室溫 | View C 冷氣 | View C 暖氣 | View C 風扇 | **View C Direct** | **View C + Kalman** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stage 3 Champion（LB **`1.68806`**） | `0.87358` | `0.43489` | `2.09546` | `2.50290` | **`1.35608`** | `0.97981` | `2.79005` | `0.08486` | `3.46081` | **`1.65907`** | **`1.64682`** |
| **P2.5 Layer 1（純週期重置特徵）** | `0.84494` | `0.43480` | `2.08342` | `2.50290`\* | `1.34220` | `0.96232` | `2.78324` | `0.08460` | `3.46081`\* | `1.65066` | — |
| **P2.5 Champion（L1 + L2 閉環滾動，LB Direct `1.65101` / Kalman `1.61464`）** | **`0.81426`** | **`0.43148`** | **`2.08270`** | **`2.49678`** | **`1.32790`** | **`0.96488`** | **`2.76229`** | **`0.08457`** | **`3.45740`** | **`1.64680`** | **`1.63682`** |
| **相對 Stage 3 Champion 淨改善** | **`-0.05932`** | **`-0.00341`** | **`-0.01276`** | **`-0.00612`** | **`-0.02818`** | **`-0.01493`** | **`-0.02776`** | **`-0.00029`** | **`-0.00341`** | **`-0.01227`** | **`-0.01000`** |

<sub>\*註：Layer 1 下游 `stage3_fan_ep` 雖進一步拉高邊界分類器 AUC（`pos` `0.93359 / 0.92708`、`sat30` `0.98068` VA），但單純靜態樹模型融入時於 View C 略增（最佳權重 `fan_ep_030` VA `2.50270` / VC `3.47089`），經嚴格雙視角把關不採用；最後由 `mix50_float_cont_ep_reset_d25_e70` 閉環軌跡融合達成雙視角淨勝（`2.49678 / 3.45740`）。</sub>

### 4.2 物理策略關鍵消融對照

- **Layer 1 單目標精選表現**：
  - 室溫：`p25_in_ep_col08` 單模型達 **`0.86479 / 0.97815`**（擊敗 Stage 2 Champion 雙模型融合 `0.87358 / 0.97981`）；`p25_in_ep_dr_med` 在 View A 衝至 **`0.84429`**（較 Stage 2 同結構 `0.88164` 大降 **`-0.03735`°F**）；融合 `blend_70_in_ep` 達 `0.84494 / 0.96232`（`blend_50_in_ep` 達 `0.84694 / 0.96073`）。
  - 冷氣：`p25_cool_col07` 未閘門前雙視角全面勝過 Stage 2（VA `0.44694 → 0.43948`、VC `2.84090 → 2.83513`），配閘門融合 `p25_cool_50_gate40` 達 `0.43480 / 2.78324`。
  - 暖氣：`p25_heat_ep_col07` 未閘門前即雙勝（VA `2.15613 → 2.14031`、VC `0.08610 → 0.08457`），搭配 `p25_heat_ep_lt_huber`（`< 2°F` raw `[-3.00, 33.77]` 零發散）與 `s1_p_heat_nohh >= 0.35` 達 `2.08342 / 0.08460`。
- **Layer 2 `hard_ep_reset` vs `float_cont_ep_reset` 對照（完全印證滑行飄移假說）**：
  - `float_cont_ep_reset | d45_e80` 雖然把 View A 室溫一度壓到 **`0.80036°F`**（`VA=1.32353`），但 9 月大量不開冷暖氣的滑行段造成 View C 室溫反彈至 `1.02127°F`（`d25_e70` 更漂移到 `1.24120°F`）；
  - **`hard_ep_reset | d45_e80`** 嚴格於開機段內遞迴、關機交還 Direct，徹底隔離滑行飄移並雙贏 View A **`1.32722`**（室溫 **`0.81426`**）與 View C **`1.64983`**（室溫 `0.96488`）。
- **依 Episode 步數分桶之誤差前後對比**：
  - **View A 室溫**：`step0` **`0.90750 → 0.82538 (-0.08212)`**、`step1_3` **`0.72818 → 0.62159 (-0.10659)`**、`step4plus` **`0.67288 → 0.58253 (-0.09035)`**、`sp0` **`0.93497 → 0.87941 (-0.05556)`**、`inactive` **`1.04025 → 1.01927 (-0.02098)`**。
  - **View C 冷氣與滑行室溫**：冷氣 `step0` **`5.79706 → 5.68055 (-0.11651)`**、`step1_3` **`6.03043 → 5.93369 (-0.09674)`**；室溫 `inactive` **`1.24381 → 1.21718 (-0.02663)`**。
- **Kalman Anchor (`λ=0.25`) 二次疊加**：
  - 以 P2.5 Direct `roll_hard_ep_reset_d45_e80` 為新底座再疊加 Kalman Anchor，在 9 月將室溫再降至 **`0.93993°F`**、整體 View C WMAE 推進至 **`1.63682`**；92 天 Test Q4 輸出為 `[57.5565, 84.8785]°F`（均值 `70.0478°F`，與 Direct `70.0479°F` 無漂移一致）。
- **Audit B (`30–50°F`) 與極寒 (`< 2°F`) 健檢**：
  - `30–50°F` Q1-66 vs non-Q1-134 對比：室溫 `+0.45%`（`68.0393 / 68.3438`）、暖氣對稱性自 Stage 3 `-43.74%` 收斂改善至 **`-42.00%`**（`3.9547 / 2.2937`）、風扇自 `-9.21%` 收斂至 **`-8.80%`**（`5.9186 / 5.3977`）。
  - Test Q4 `< 2°F`（`7,848` 筆）均值：`indoor=67.6341`, `cooling=0.0`, `heating=8.1863`（較 Stage 3 `7.7886` 合理抬升）, `fan=9.5871`。

---

## 5. 執行環境、指令與匯出產物

- **環境與硬體**：`ws1 / ws2 / ws3 / ws4 / ws6`（Dual Intel Xeon Platinum 8352V, LightGBM `4.6.0`, Python `3.12.16`, `.venv/bin/python`；`xgboost / catboost / torch` 尚待 P4 安裝）。
- **可重現執行指令序列**：
  1. `kaggle competitions submit -c ntu-115-1-ml-learning-tech-reg-game -f submissions/lightgbm_dag_p2_stage3_champion_direct.csv ...`（Ref `59401488`, LB `1.68806`）
  2. `.venv/bin/python src/p25_episode_trajectory.py --mode verify`
  3. Wave 1（同步至 `ws1/3/4/6` 之 `/var/tmp/b13902103/ml_reg_p25_in` 並設定 `OMP_NUM_THREADS=<n_jobs> OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`）：分別於 `ws1` (`p25_in_ep_col08`, `p25_in_ep_dr_med`)、`ws2` (`p25_cool_ep_col08`)、`ws3` (`p25_cool_ep_col07`)、`ws4` (`p25_heat_ep_col07`)、`ws6` (`p25_heat_ep_lt_huber`) 執行 `--mode stage2_ep`。
  4. Wave 2：於 `ws1` 執行 `--mode stage3_fan_ep`，於 `ws2` / `ws3` 執行 `--mode rollout --reset-mode hard_ep_reset` 與 `float_cont_ep_reset`。
  5. Wave 3（`ws2`）：`OMP_NUM_THREADS=40 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python src/p25_episode_trajectory.py --mode assemble --n-jobs 40`
  6. Kaggle 雙版提交（`2026-12-06 01:54 UTC`，剩餘配額 `3` 次）：
     - `kaggle competitions submit -c ntu-115-1-ml-learning-tech-reg-game -f submissions/lightgbm_dag_p25_episode_champion_direct.csv ...`（Ref `59417613`, LB **`1.65101`**）
     - `kaggle competitions submit -c ntu-115-1-ml-learning-tech-reg-game -f submissions/lightgbm_dag_p25_episode_champion_kalman.csv ...`（Ref `59417617`, LB **`1.61464`**）
- **已驗證匯出與實測提交檔**：
  - [lightgbm_dag_p25_episode_champion_direct.csv](../../submissions/lightgbm_dag_p25_episode_champion_direct.csv)（`26.57 MB`, `883,201` 行；Ref `59417613`, **Public LB `1.65101`**；mean `70.04790 / 0.66624 / 1.65842 / 5.22649`，`fan` 嚴格符合 `0.25m` 刻度）
  - [lightgbm_dag_p25_episode_champion_kalman.csv](../../submissions/lightgbm_dag_p25_episode_champion_kalman.csv)（`33.81 MB`, `883,201` 行；Ref `59417617`, **Public LB `1.61464`**；室溫換為 Kalman `λ=0.25` 均值 `70.04779`，其餘三項相同）
- **暫存模型產物（`ws2` 本機 `scratch/p25_work/`）**：`p25_champion_oof.npz`、`p25_kalman_preds.npz`、`p25_champion_summary.json` 及各消融 OOF。

## 6. 限制與未竟之處

1. **Test Q4 `30–50°F` 結構性負偏仍存**：雖由 `-43.74%` 收斂至 `-42.00%`，但單一 LightGBM 家族下，未看過 Q1 冬季的 134 戶仍靠「跨戶氣候鄰居平均先驗」遷移，需要 **P3 Curriculum Pseudo-Labeling** 與 **P4 跨家族架構**進一步補齊對稱性。
2. **滑行期（`inactive`）室溫誤差仍居全桶最高**（`1.019°F` VA / `1.217°F` VC）：因為無主動冷暖氣開機時缺乏週期重置錨點，單純樹特徵對被動建物 RC 散熱曲線表達仍受限，適合於 **P4 PyTorch 1D-CNN / GRU 序列模型**直接以時序神經網路接手。
