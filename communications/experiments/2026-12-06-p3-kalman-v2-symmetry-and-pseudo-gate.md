# 實驗紀錄：P3 Kalman v2 物理錨點升級、冷季對稱性修復與單家族 Pseudo-Label 把關實測（Kaggle Public LB `1.59451`）

- **實驗日期**：2026-12-06
- **Git 分支**：`exp/hvac-dag-p2`
- **主執行程式**：[src/p3_kalman_symmetry_pseudo.py](../../src/p3_kalman_symmetry_pseudo.py)
- **前置鎖定基準**：P2.5 Episode-Reset Champion（[2026-12-06-p25-episode-cycle-reset-trajectory.md](2026-12-06-p25-episode-cycle-reset-trajectory.md)）：
  - View A (`region_load_viewA`)：**`1.32790`**（`in 0.81426`, `cool 0.43148`, `heat 2.08270`, `fan 2.49678`）
  - View C (`sep_forward`)：Direct **`1.64680`** / +Kalman(`λ=0.25`) **`1.63682`**（`in 0.96488 / 0.93993`, `cool 2.76229`, `heat 0.08457`, `fan 3.45740`）
  - **Kaggle Public LB 實測**：Direct **`1.65101`**（Ref `59417613`）／ **Kalman `1.61464`**（Ref `59417617`）

---

## 1. 實驗目的與根因診斷

1. **升級 Kalman Anchor 室溫骨幹（`kalman_v2`）**：P2.5 初版 Kalman 僅靠 `0.25` 阻尼就將 Public LB 從 `1.65101` 拉低 `-0.03637` 至 `1.61464`，但其 `ΔT` 物理模型仍吃舊版 Stage 1 冷暖氣估計與 `household_id`；檢驗加入 **P2.5 閉環冷暖氣＋週期重置特徵**與**無住戶 ID 對稱 `ΔT` 分支**能否同步推進 View A、`VA_SM` 與 View C。
2. **補齊 134 戶無 Q1 冬季之冷季對稱性（`s1_heat_nohh_pure` + `sym_heat` + `refresh_fan`）**：
   - Test Q4（`883,200` 筆）僅 **`66` 戶（`291,456` 筆）有 Q1 紀錄**，其餘 **`134` 戶（`591,744` 筆，佔 `67%`）為 4–9 月加入**（`45` 戶 Apr–May、`89` 戶 Jun–Sep，且 `62/134` 戶在 `train.csv` 全期暖氣為零或無紀錄）。
   - 上一版 `with_hh` 暖氣模型仍直接/間接洩漏住戶身分：`household_id`、`10` 個 `HH_FINGERPRINT_COLS`、`55` 個單戶專屬 `custom_*` 排程，以及含負偏的舊 Stage 1 `s1_heat`（於 `E3` 累積器產生 `-44.82%` 系統偏移），導致 Test Q4 `30–50°F` 區間 `134` 戶預測暖氣比 `Q1-66` 戶低 `-42.00%`。
   - **重要方法學結論**：即使在無外顯 `household_id` 下，若不遮罩 `val_hh` 之 4–5 月紀錄，一般 View A 仍高估微調空間；需增設 **`VA_SM`（View A-SummerMask）** 精準模擬 `89` 戶 Jun–Sep 全無春季與冬季紀錄之場景，並以 Empirical Bayes exposure 動態路由切換 `with_hh` 與對稱 `nohh`。
3. **無洩漏驗證「單家族 LightGBM → LightGBM Curriculum Pseudo-Labeling」**：
   - 以 Gate 3 嚴格於 `View A`、`VA_SM`、`View C` 驗證同家族半監督偽標籤是否真的勝過 Teacher，避免 confirmation bias（尤其 `with_hh` 學生模型在 `134` 戶冷季回退之風險），並依 **P3 Fallback Policy** 在單家族失效時保留 Wave 1–2 物理對稱骨架直接推進至 P4 跨家族 Ensemble。

---

## 2. 資料來源、前處理與新設驗證視角 `VA_SM`

- **資料來源**：`data/raw/train.csv`（`1,315,200` 列，2017 Jan–Sep，200 戶）與 `data/raw/test.csv`（`883,200` 列，2017 Oct–Dec Q4，200 戶）；評分指標為 competition **Weighted MAE**：`w = [0.4, 0.2, 0.2, 0.2]` 對應 `[indoor_temperature, cooling_energy, heating_energy, fan_energy]`（定義於 [src/baseline.py](../../src/baseline.py)）。
- **前處理與 `make_symmetric_nohh_df`（`76` 欄嚴格對稱矩陣）**：
  - 剔除 `household_id` 與全部 `10` 個 `HH_FINGERPRINT_COLS`（`hh_peak_utc_hour`, `hh_cool_sp_mean`, `hh_heat_sp_mean`, `hh_deadband_med`, `hh_cool_sp_std`, `hh_heat_sp_std`, `hh_outdoor_mean`, `cool_sp_rel_hh`, `heat_sp_rel_hh`, `outdoor_rel_hh`）。
  - 將 `55` 個單戶專屬 `custom_*` `Schedule` 類別強制折疊為 `__CUSTOM__`，固定為 `6` 類 `STD_SCHEDS = ["Home", "Sleep", "Away", "Awake", "__MISSING__", "__CUSTOM__"]`。
  - 新增 `8` 氣候區分類欄位 `climate_region`（`CLIM_REG_DTYPE`，僅依外生氣象區域分群）。
- **三個主驗證視角 ＋ 審計指標**：
  1. **`View A`（`region_load_viewA`）**：8 氣候區＋負載強度分層 5-Fold（每折抽離約 13 戶 Q1 冬季資料作為目標，驗證對未知冬季住戶之 Q1 外推表現）。
  2. **`VA_SM`（`build_summer_masked_view_a_folds`，View A-SummerMask）**：**維持完全相同之 `val_idx`（同列比較）**，但將 `val_hh` 於 `2017-06-01` 之前（`Jan–May`）的紀錄全數自 `fit_idx` 移除（各折精準移除 `[38064, 38064, 38064, 38064, 40992]` 筆 4–5 月紀錄），斷絕「透過 4–5 月加熱尾巴或排程記住 `val_hh`」，完整模擬 Test Q4 的 `89` 戶 `Jun–Sep` 住戶。
  3. **`View C`（`sep_forward`）**：以 1–8 月訓練、盲測 9 月（包含大量 `inactive` 與夏轉秋過渡期）。
  4. **Test Q4 Audit B（`30–50°F` 冷季對稱審計）**與 **`< 2°F`（`7,848` 筆）極寒物理合理性檢核**。

---

## 3. 使用之特徵與模型架構（Wave 1A / 1B / 2）

### 3.1 Wave 1A：`Kalman v2` 物理遞迴室溫骨幹（`--mode kalman_v2`）
- **核心公式**：維持 1-step noisy-lag `ΔT` 預測＋錨點阻尼更新：
  - `T_pred(t) = clip(T_kal(t-1) + f_dT(x_t, T_kal(t-1)), 40, 100)`
  - `T_kal(t) = (1 - λ_eff) * T_pred(t) + λ_eff * T_direct(t)`，於每 30 分鐘時序向量化批次遞迴 `_run_kalman_rollout_fast`（與原版 `_run_kalman_rollout` 實測 `max_abs_diff = 0.00e+00`），View C 以 `Aug 31 23:30` 真實室溫銜接 9 月，Test Q4 以 `Sep 30 23:30` 銜接 10–12 月（共 `200` 戶起始錨點，92 天無漂移）。
- **特徵來源**：
  - `kal_v1_repro` / `kal_v2_nohh`：外生路由特徵 `in_cols` + `(s1_cool, s1_heat, T_prev, Out - T_prev, CSP - T_prev, HSP - T_prev, (T_prev - HSP)/db)`；`kal_v2_p25ep*` 版將 `(s1_cool, s1_heat)` 升級為 P2.5 閉環輸出 `p25_ch` 並新增 `8` 欄 `EP_KAL_COLS`（`sp_step`, `sp_csp_jump_start`, `sp_hsp_jump_start`, `cool_ep_active`, `heat_ep_active`, `float_ep_active`, `float_ep_step`, `float_ep_cum_out_drift`）。
- **明確超參數（`_fit_kalman_dt_model`）**：`LGBMRegressor(objective="regression_l1", n_estimators=500, learning_rate=0.05, num_leaves=31, colsample_bytree=0.7, subsample=0.8, subsample_freq=1, force_col_wise=True, random_state=43 + fold_i)`，訓練前一步室溫加註高斯雜訊 `N(0, 0.5)`；其餘 LightGBM 參數（`min_child_samples=20`, `max_depth=-1`, `reg_alpha=0.0`, `reg_lambda=0.0` 等）沿用 LightGBM `4.6.0` 預設。
- **Gate 1A 勝出組合（`kal_blend_p25ep` `w30@0.30`）**：`0.30 × f_dT(p25ep_with_hh) + 0.70 × f_dT(p25ep_nohh)` 搭配 `λ_act = λ_flt = 0.30`（Direct 錨點為 P2.5 `hard_ep_reset d45_e80`）。

### 3.2 Wave 1B：冷季對稱暖氣與 Empirical Bayes 曝光路由（`--mode s1_heat_nohh` ＋ `--mode sym_heat`）
1. **`s1_heat_nohh_pure`**：以 `76` 欄嚴格對稱矩陣重訓 Stage 1 暖氣估計（VA 5-fold、VA_SM 5-fold、Q2–Q3 LOMO、VC LOBO+Sep；`n_estimators = S1_V2_FIXED_CFG["heating_energy"]`, `learning_rate=0.05, num_leaves=31, colsample_bytree=S1_V2_REG["colsample_bytree"], subsample=S1_V2_REG["subsample"], subsample_freq=S1_V2_REG["subsample_freq"], random_state=42`, `regression_l1`），取代舊 Stage 1 `s1_heat` 後重建對稱週期特徵 `E3_sym`（實測 Test Q4 `30–50°F` 下 `heat_ep_cum_s1_heat_prev` 於 `Q1-66` 與 `NQ1-134` 平均為 `22.539` vs `22.562` = `+0.1%`，幾乎零洩漏）。
2. **Stage 2 對稱分支（`nohh_raw`）**：由 `nohh_h07`（標準 L1 + TAES, `colsample=0.7`, `_eval_split_taes_custom`）與 `nohh_hlt`（`linear_tree=True, lt_objective="huber", lt_lambda=50.0, lt_min_child=200, lt_max_depth=6, lt_num_leaves=31, lt_huber_alpha=5.0`，使用 `EP_HEAT_LT_COLS` 與 `_select_lt_cols` 精簡特徵，`< 2°F` 實測 `raw_min=-1.934, raw_max=33.781` 通過防爆尾檢查）以 `50/50` 融合。另外測試加入 `compute_sym_cool_per_deg(temp_thresh=72.0, shrink_m=50.0)` 的 `nohh_symcool`：雖降 VA/VASM 至 `2.16429 / 2.32785`，但使 View C 退化 `+0.00011` (`0.08396 → 0.08407`)，依雙視角紀律正式**不採用**。
3. **Empirical Bayes 動態曝光路由（`EB_K150_tau40`）**：
   - 對每戶在「當折訓練集（View A / VA_SM / View C fit_idx，Test Q4 用全量 `train.csv`）」實際出現過正暖氣（`heating_energy > 0`）的筆數 `N_hpos(h)` 計算路由權重：
     $$w_{hh}(h) = \frac{N_{\text{hpos}}(h)}{N_{\text{hpos}}(h) + K_{\text{EB}}}, \quad K_{\text{EB}} = 150$$
   - 最終暖氣預測：`ŷ_heat = 1[s1_p_heat_nohh >= 0.40] · (w_hh(h) · ŷ_whh + (1 - w_hh(h)) · ŷ_nohh)`（有真實冬天紀錄的 Q1 戶自動保有高度個人化 `with_hh`；`N_hpos=0` 的無冬天戶 `w_hh=0` 嚴格走對稱 `nohh`；`cooling_energy` 無未見冷季問題，維持 P2.5 Champion `0.43148 / 2.76229`）。

### 3.3 Wave 2：`Refreshed Fan` 風扇上游重接（`--mode refresh_fan`）
- 將升級後的 `(Kalman v2 室溫, P2.5 冷氣, EB 對稱暖氣)` 重新代回 Stage 3 零洩漏物理公式 `fan_phys`、`CORE_S3_COLS + TEMPORAL_S3_COLS (+ PHYS_S3_COLS)` 與雙峰邊界分類器（`P_pos < 0.20 → 0.0`、`P_sat30 >= 0.65 → 30.0`，`0.25m` 刻度四捨五入），重訓 `residual`（`col=0.7, lr=0.03, max_iter=2000, es=100`；VA `iter_mean=12.0`）與 `direct`（`col=0.8, lr=0.03, max_iter=2000, es=100`；VA `iter_mean=627.4`）以 `0.7 / 0.3` 融合。
- Gate 2 比較與 P2.5 閉環風扇（`rollout_float_cont d25_e70`）之配比，**`p3_mix50_roll`（50% Refreshed S3 + 50% P2.5 Rollout）** 於 `View A` 與 `View C` 雙視角同步淨勝並斬半 Audit B 落差。

---

## 4. 實驗結果總表與消融對照

### 4.1 Wave 1A：`Kalman v2` 消融比較（目標：`indoor_temperature` MAE）

| 模型變體與 `(λ_act, λ_flt)` 設定 | View A MAE | `VA_SM` MAE | View C MAE | 備註 |
| :--- | :---: | :---: | :---: | :--- |
| `kal_v1_repro` `(0.25, 0.25)`（對照基準） | `0.79227` | `0.84152` | `0.93879` | P3 環境重現版（seed=43；P2.5 seed=42 VC `0.93993`） |
| `kal_v2_nohh` `(0.30, 0.30)` | `0.79388` | `0.80821` | `0.94396` | `VA_SM` 大降 `-0.03331`，VA/VC 略弱 |
| `kal_v2_p25ep` `(0.25, 0.25)` | `0.78735` | `0.84292` | `0.93699` | P2.5 閉環冷暖 + `EP_KAL_COLS` 雙降 VA/VC |
| `kal_v2_p25ep` `(0.15, 0.25)`（最佳解耦） | `0.78513` | `0.84774` | `0.93400` | 開機弱錨點 + 滑行強錨點 |
| `kal_v2_p25ep_nohh` `(0.30, 0.30)` | `0.78836` | **`0.80569`** | `0.94094` | 無 ID 版最低 `VA_SM` |
| **`kal_blend_p25ep` `w30@(0.30, 0.30)`（Gate 1A 勝者）** | **`0.78504`** | **`0.80656`** | **`0.93696`** | `0.3×with_hh + 0.7×nohh` **全視角三贏基準**；Test Q4 `[57.5151, 84.4926]°F`, mean `70.02283`（Q1 `69.80496` / NQ1 `70.13015`） |
| `kal_blend_p25ep` `w50@(0.15, 0.25)`（備查） | `0.78207` | `0.81823` | `0.93357` | VA/VC 極低，`VA_SM` 略遜 `w30@0.30` |

### 4.2 Wave 1B & Wave 2：`heating_energy` 與 `fan_energy` 對稱與重接結果

| 目標 / 模型版本 | View A | `VA_SM` | View C | Audit B (`30–50°F` Q1 vs NQ1) | Audit B (`30–50°F` Q1 vs JS89) | Q4 `< 2°F` Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`heating_energy`** | | | | | | |
| 基準：P2.5 `with_hh` Champion | `2.08270` | `2.36283` | `0.08457` | `-42.00%` | — | `8.1863` |
| `s1_heat_nohh_pure`（76 欄 Stage 1） | `2.46308` | `2.59192` | `0.10402` | **`-7.17%`** | **`-11.83%`** | — |
| `nohh_h07`（L1 對稱基底） | `2.17147` | `2.33952` | `0.08396` | — | — | — |
| `nohh_symcool`（加 `sym_cool_per_deg`） | `2.16429` | `2.32785` | `0.08407` | — | — | — （未選入） |
| `nohh_hlt`（LT Huber 對稱基底） | `2.31228` | `2.45485` | `0.13639` | — | — | `raw_max=33.781` (安全) |
| **`EB_K150_tau40`（Gate 1B 勝者）** | `2.08730` | **`2.28441`** | **`0.08422`** | **`-21.31%`** | **`-26.33%`** | **`9.5321`** |
| `EB_K300_tau40`（次佳對照） | `2.08966` | `2.28174` | `0.08416` | `-20.14%` | `-25.42%` | `9.5832` |
| **`fan_energy`** | | | | | | |
| 基準：P2.5 `fan` Champion | `2.49678` | `2.49678` | `3.45740` | `-8.80%` | `-10.59%` | `9.5871` |
| 零訓練 `fan_phys`（代 P3 上游） | `2.52377` | `2.89228` | `3.58025` | — | — | — |
| `p3_s3_only` | `2.50471` | `2.90548` | `3.46001` | `-0.61%` | `+0.36%` | — |
| **`p3_mix50_roll`（Gate 2 勝者）** | **`2.49077`** | `2.66808` | **`3.45106`** | **`-4.48%`** | **`-4.97%`** | **`10.0739`** |

### 4.3 P3 Wave 1–2 Champion vs 上版 P2.5 Kalman（Kaggle Public LB `1.61464 → 1.59451`）

| 版本 | View A WMAE | `VA_SM` WMAE | View C WMAE | Audit B Heat `30–50°F` | Audit B Fan `30–50°F` | Kaggle Ref & **Public LB** |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| P2.5 Episode Direct | `1.32790` | — | `1.64680` | `-42.00%` | `-8.80%` | Ref `59417613`: **`1.65101`** |
| P2.5 Episode + Kalman (`v1@0.25`) | `1.32790` | — | `1.63682` | `-42.00%` | `-8.80%` | Ref `59417617`: **`1.61464`** |
| **P3 Wave 1–2 Champion（無單家族 pseudo）** | **`1.31593`** (`-0.01197`) | **`1.39942`** | **`1.63430`** (`-0.00252`) | **`-21.31%`**（偏差砍半） | **`-4.48%`**（偏差砍半） | Ref **`59429454`**: **`1.59451`（`-0.02013`）** |

- **關鍵驗證洞見**：本地 `View C` 僅降 `-0.00252`，但 Kaggle Public LB 實測大降 **`-0.02013`** 並突破 **`1.60` 大關（`1.59451`）**，證明 Test Q4 佔 67% 權重的 `134` 戶無冬季紀錄住戶，確實從 `VA_SM` 對稱修復（`Kalman v2` `nohh` 混合 ＋ `EB_K150_tau40` 暖氣 ＋ `Refreshed Fan`）獲得遠大於單一 9 月視角的實質泛化紅利。

### 4.4 Wave 3：`pseudo_gate` 單家族半監督把關結果（啟動 Fallback Policy）

在 `teacher_committee.npz`（Q4 離散度中位數 `std_medians_q4`: `in=0.204, cool=0.0, heat=0.0, fan=0.2275`）上執行 4 組課程權重排程（`C1_hi60_w20`, `C2_hi60_w35`, `C3_inv_w30`, `C4_inv_w50`），均嚴格不開啟驗證集 early stopping 洩漏：

| 目標 | 執行節點與耗時 | Teacher Baseline (`VA / VASM / VC`) | Gate 3 結果與現象 | 最終處置 |
| :--- | :---: | :---: | :--- | :--- |
| **`cooling_energy`** | `ws4` (`4487.43s`) | `0.43148 / 0.43148 / 2.76229` | 8/8 候選於 `VASM`（`0.43684..0.44794`）與 `VC`（`2.76974..2.79797`）全面退化 | `accepted=False`（保留 Teacher） |
| **`fan_energy`** | `ws3` (`9956.66s`) | `2.49077 / 2.66808 / 3.45106` | 8/8 候選三視角全面退化：`VA` `+0.00197..+0.03674`、`VASM` **`+0.10275..+0.25280`**、`VC` `+0.00796..+0.03308` | `accepted=False`（保留 Teacher） |
| **`heating_energy`** | `ws6` (`3909.12s`) | `2.08730 / 2.28441 / 0.08422` | 純 `stu_whh` 於 `VASM` 崩潰至 `2.43738..2.45033`（`+0.153..+0.166`）；`C3_inv_w30_mix50_whh` 雖在 `VA` (`2.08469`) 與 `VC` (`0.08400`) 微勝而被舊版寬鬆規則標為 `True`，但 **`VASM=2.33578` 實質退化 `+0.05137`** | **收緊 Gate 3（`ok_vasm_no_reg <= +0.002`）＋ `--ignore-pseudo` 拒收**（保留 `EB_K150_tau40`） |
| **`indoor_temperature`** | `ws2`（`~3h51m` 手動終止） | `0.78504 / 0.80656 / 0.93696` | 因重訓 22 個 `dT` 模型＋雙配方(`c07+dr`)×4 排程共 `110` 模型 / `83,028` 棵樹耗時過長，且前 3 目標已證實單家族 Pseudo 無效而中止 | 中止未採用（保留 `kal_blend_p25ep`） |

**單家族 Pseudo-Label 失效與系統反思結論**：
1. 同家族（LightGBM → LightGBM）缺乏正交歸納偏置，且委員會 `std` 在 `cool/heat` 中位數為 `0.0` 缺乏鑑別力，強化教師自身的系統誤差與雜訊；
2. 對於缺乏 Q1 紀錄的 `134` 戶，直接讓吃得到 `household_id` 的 `with_hh` Student 學習低權重 (`<=0.35`) Q4 pseudo-label，仍會被訓練集 `weight=1.0` 的零暖氣歷史蓋過，未來即使在跨家族 Ensemble 後做偽標籤，暖氣也必須僅餵給 **`nohh` 或純時序模型**並保留 EB 保護；
3. **工程紀律修正**：概念驗證 Gate 不應同時乘上「4 組排程 × 多子模型配方 × 重訓未快取上游（110 模型）」；P4 起強制採「單一預設設定先過門檻、上游 booster 快取、先單主幹後擴展」策略。

---

## 5. 可重現執行指令與產出檔案

- **運算環境**：`ws1`–`ws6`（Dual Intel Xeon Platinum 8352V, 144 cores / 755 GiB RAM），Python `3.12.16` (`.venv/bin/python`)，LightGBM `4.6.0`，執行緒皆顯式限縮（`OMP_NUM_THREADS=36..64 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`）。
- **主要重現指令序（`work-root` 為本機/遠端 `scratch`）**：
  1. 檢查與等價性測試：`OMP_NUM_THREADS=36 ... .venv/bin/python src/p3_kalman_symmetry_pseudo.py --mode verify --n-jobs 36`
  2. Wave 1A 分散至 `ws1/3/4/6` 平行跑四個 `--kalman-variant` 後於 `ws2` `--kalman-variant merge` 合併：`.venv/bin/python src/p3_kalman_symmetry_pseudo.py --mode kalman_v2 --kalman-variant <var> --n-jobs 64`
  3. Wave 1B（`ws5`）：`.venv/bin/python src/p3_kalman_symmetry_pseudo.py --mode s1_heat_nohh --n-jobs 64` 與 `--mode sym_heat --n-jobs 64`
  4. Wave 2（`ws1` → `ws2`）：`--mode refresh_fan --n-jobs 64`、`--mode build_teacher --n-jobs 36`
  5. Wave 3（Gate 3 單家族驗證，各目標獨立平行於 `ws2/3/4/6`）：`--mode pseudo_gate --target <target> --n-jobs 64`
  6. Wave 4 組裝與驗證（不納入單家族偽標籤）：
     `OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python src/p3_kalman_symmetry_pseudo.py --mode assemble --work-root /home/student/13/b13902103/.gemini/antigravity-cli/brain/c08e91b7-b568-46ff-8aeb-1ec22067acc8/scratch --ignore-pseudo --export-submissions --n-jobs 16`
  7. Kaggle CLI 提交與查詢：
     `.venv/bin/kaggle competitions submit -c ntu-115-1-ml-learning-tech-reg-game -f submissions/lightgbm_p3_kalman_champion.csv -m "P3 Wave 1-2 Kalman v2 + Cold-Season Symmetry + Refreshed Fan (no single-family pseudo, VA 1.31593 / VASM 1.39942 / VC 1.63430)"`
- **正式提交產物與檢驗數據**：
  - [submissions/lightgbm_p3_kalman_champion.csv](../../submissions/lightgbm_p3_kalman_champion.csv)（`27M`、`883,201` 行、`0` NaN；Test Q4 mean `70.02284 / 0.66624 / 1.97335 / 5.34455`、min `57.515125 / 0.0 / 0.0 / 0.0`、max `84.49261 / 53.777454 / 55.347534 / 30.0`、`fan` 嚴格對齊 `0.25m` 刻度；**Kaggle Ref `59429454`, Public LB `1.59451`**）。
- **本機 Scratch 中繼檔（`/home/student/13/b13902103/.gemini/antigravity-cli/brain/c08e91b7-b568-46ff-8aeb-1ec22067acc8/scratch/p3_work/`）**：`kalman_v2_preds.npz`、`kalman_v2_ablation.json`、`s1_heat_nohh_pure.{npz,json}`、`sym_heat_oof.npz`、`sym_heat_summary.json`、`refresh_fan_oof.npz`、`refresh_fan_summary.json`、`teacher_committee.npz`、`teacher_summary.json`、`pseudo_gate_{cooling,heating,fan}_energy.json`、`p3_champion_oof.npz`、`p3_champion_summary.json`。

---

## 6. 限制與下一步（轉入 P4 跨家族 Ensemble）

1. **Test Q4 `30–50°F` 暖氣仍存 `-21.31%` 殘餘落差**：純靠單一 LightGBM 家族的對稱特徵與 EB 路由已將偏差砍半（`-42.00% → -21.31%`），剩餘差距來自樹模型於極端低溫／跨戶平滑響應與 `inactive` 滑行室溫曲線的表達上限，與 `36–55°F` 區域內部分住戶實體供暖設備差異。
2. **依 P3 Fallback Policy 啟動 P4**：正式將 **Cross-Family Ensemble（CatBoost + XGBoost + PyTorch 1D-CNN/GRU）** 調至 Pseudo-Label 之前，先建立多架構互補並再評估是否執行 **P5 跨家族 Pseudo-Labeling**。
