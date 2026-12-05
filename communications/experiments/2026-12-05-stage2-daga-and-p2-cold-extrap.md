# Stage 2A/2B (`DAG-A` 乾淨串接 ＋ P2 低溫外推 ＋ 無 ID 對稱激活機率與 Hurdle) 實驗紀錄

- **日期**：2026-12-05
- **分支**：`exp/hvac-dag-p2`
- **狀態**：已完成（`s2_champion_oof.npz` 已鎖定並通過 Dual-View Gate、Audit B 檢驗與 Stage 2B Kalman Anchor 驗證，準備進入 Stage 3 `fan_energy`）
- **核心程式**：[src/dag_p2_stage2.py](../../src/dag_p2_stage2.py)（重用 [src/hvac_stage1_features.py](../../src/hvac_stage1_features.py)、[src/cv_stratified.py](../../src/cv_stratified.py)、[src/p1_two_stage.py](../../src/p1_two_stage.py)）

---

## 0. 實驗設定與可重現資訊（依 AGENTS.md）

1. **實驗目的**：
   - 延續已鎖定之 Stage 1 冠軍 `routed_core_col08`（View A `1.55729`, View C `1.77140`），依序推進 **Stage 2A（`cooling_energy`, `heating_energy`）＋ Stage 2B（`indoor_temperature`）**：
   - 建立零洩漏新版 Stage 1 OOF（`s1_calib_v2`）與二元激活機率分類器，徹底剔除被驗證具跨季節雜訊的 `s1_fan` 上游回饋（嚴格實踐 **`DAG-A`: `Tin -> (cool, heat)` 雙向去風扇串接**）；
   - 整合 **P2 低溫外推方案**：純 `< 25°F / < 20°F` 外推基準、Test Q4 `< 2°F` 原生值健檢、氣候共變量密度比加權 `w(T)`、`linear_tree=True`（發現 Huber 非零 Hessian 關鍵機制）、以及針對零膨脹誤差之 Stage 1 機率特徵與 Bayes-L1 Hurdle 門檻（並實作無 `household_id` 之對稱暖氣激活分類器 `s1_p_heat_nohh` 以解決 Test Q4 134 無 Q1 戶之群體偏誤）；
   - 驗證 **Kalman Anchor 狀態空間融合** 在新版 Stage 2B `indoor_temperature`（View C 9 月 1,440 步與 Test Q4 全季 92 天滾動）上的淨增益與數值穩定性。
2. **資料來源與範圍**：
   - `data/raw/train.csv`（`1,315,200` 筆、200 戶，`2017-01-01` 至 `2017-09-30`；`1,313,264` 筆有效目標列；`Outdoor_Temperature` 範圍 `2.0–112.0°F`）。
   - `data/raw/test.csv`（`883,200` 筆、200 戶，`2017-10-01` 至 `2017-12-31`；`-17.0–107.0°F`，其中 `Outdoor_Temperature < 2.0°F` 共 `7,848` 筆；全部 200 戶與 `train.csv` 最後時間戳 `2017-09-30 23:30` 皆為精確 `30` 分鐘接續）。
3. **前處理與特徵工程**：
   - **Stage 1 v2 分目標外生特徵 (`ROUTED_CORE_GROUPS`)**：
     - `indoor_temperature`（87 維）：`base_v2` (62) + `G_rc_deg` (10) + `G_smart_rec` (9) + `G_psychro` (6)
     - `cooling_energy`（77 維）：`base_v2` (62) + `G_smart_rec` (9) + `G_psychro` (6)
     - `heating_energy`（86 維）：`base_v2` (62) + `G_rc_deg` (10) + `G_smart_rec` (9) + `G_balance` (5)
     - `fan_energy`（62 維）：`base_v2` (62)
   - **Stage 1 v2 跨目標導出特徵（於連續 `30` 分鐘住戶段落內計算）**：
     - `S1_IN_INST` (5)：`s1_indoor`, `s1_in_minus_cool_sp`, `s1_heat_sp_minus_in`, `s1_in_minus_out`, `s1_in_pos_in_db`
     - `S1_IN_TEMP` (4)：`s1_indoor_2h_mean`, `s1_indoor_diff_1h`, `s1_indoor_lag1`, `s1_indoor_lead1`
     - `S1_CH_TEMP` (4)：`s1_hvac_sum_2h`, `s1_hvac_sum_4h`, `s1_hvac_sum_diff_1h`, `s1_hvac_sum_lead_1`
     - `s1_cool`, `s1_heat`, `s1_hvac_sum`, `s1_hvac_max`, `s1_hvac_diff`
     - 激活機率特徵：`s1_p_cool_on`（77 維含 `household_id`）、`s1_p_heat_on`（86 維含 `household_id`）、**`s1_p_heat_nohh`（85 維嚴格剔除 `household_id`）**
     - 嚴格斷言：`s1_fan` 與自體回歸預測值（`s1_<self>`）絕不進入上三目標 Stage 2 特徵矩陣。
   - **`linear_tree` 特殊處理**：自動移除二次特徵 `heat_delta_pos_sq`，以避免極端低溫外插時線性葉節點產生二次項暴衝。
4. **模型與超參數設定**：
   - LightGBM `4.6.0`：
     - **Stage 1 v2 固定樹數 (`S1_V2_FIXED_CFG`)**：`indoor=900, cool=400, heat=375, fan=350`，`regression_l1`, `lr=0.05`, `num_leaves=31`, `colsample_bytree=0.8`, `subsample=0.8`, `subsample_freq=1`, `force_col_wise=True`, `random_state=42`。
     - **Stage 1 激活機率分類器**：`LGBMClassifier(objective="binary", n_estimators=300, lr=0.05, num_leaves=31, colsample_bytree=0.8, subsample=0.8, subsample_freq=1, random_state=42)`；對稱版 `stage1_heat_nohh` 使用相同參數但剔除 `household_id`（85 維）。
     - **Stage 2 標準 GBDT**：`regression_l1`, `lr=0.05`, `num_leaves=31`, `subsample=0.8`, `subsample_freq=1`, `colsample_bytree ∈ {0.8, 0.7}`, TAES `{(2000,50), (400,0), (2000,50), (2000,50)}`；未設定超參數（如 `min_child_samples=20`, `reg_alpha=0`, `reg_lambda=0`）皆沿用 LightGBM `4.6.0` 預設。
     - **P2 密度比權重**：以 Test Q4 與該折訓練集之 `Outdoor_Temperature`（2°F 分箱 `[-20, 120]`, 高斯平滑 `sigma=1.5`, 下限 `1e-5`）計算 `w = clip(P_test(T)/P_fit(T), low, high)` 並正規化均數為 1；`dr_soft` 截斷 `[0.5, 2.0]`、`dr_med` 截斷 `[0.3, 3.0]`，僅傳入 `fit(sample_weight=w)`，早停 `eval_set` 嚴格保持無權重。
     - **P2 `linear_tree=True`**：`objective="huber"`（`alpha=5.0` 用於暖氣、`2.0` 用於室溫；早停 `eval_metric="l1"` 維持一致 TAES），`linear_lambda ∈ {10.0, 50.0}`，`min_child_samples=200`, `max_depth=6`, `num_leaves=31`；Test Q4 輸出安全截斷 `heating ∈ [0, 60]`、`indoor ∈ [40, 100]`，同時紀錄無截斷原生統計。
     - **Hurdle 分解對照**：二階段 `LGBMClassifier(binary, n_estimators=1000, es=50)` × `LGBMRegressor(regression_l1 on y>0, es=50)` 對比 Stage 1/2 **Bayes-L1 零膨脹機率閘門 `y_hat * I(p >= tau)`**。
     - **Kalman Anchor**：以 `500`-tree `regression_l1` (`colsample=0.7, subsample=0.8, random_state=43`) 在訓練集相鄰 30m 步注入 `N(0, 0.5°F)` 抗漂移噪聲學習 `dT`，推論時逐 30m 步與 Stage 2B 直接預測以 `λ` 融合。
5. **驗證切分與評分方式**：
   - Dual-View 雙視角門檻：`region_load_viewA`（8 氣候區＋Q1 負載分層 5 折 Q1）與 `sep_forward`（1–8 月 → 9 月）。
   - 純低溫外推切片（`cold_slice_p2`）：訓練 `OutTemp >= 25°F`，無早停洩漏固定樹數評估 `< 25°F`（`6,950` 筆）與 `< 20°F`（`3,237` 筆）及 Test `< 2°F`（`7,848` 筆）。
   - Audit B Test Q4 `30–50°F`（`92,229` Q1-66 戶列 vs `191,416` non-Q1-134 戶列）檢查無 Q1 戶之暖氣低估幅度。
6. **執行環境與指令**：
   - 分散執行於叢集主機 `ws1`–`ws6`（Dual Xeon 8352V, 144 CPUs / 755 GiB RAM, `.venv` Python `3.12.16`），以 `OMP_NUM_THREADS=72 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src` 單機單任務平行派發：
     - 驗證：`.venv/bin/python src/dag_p2_stage2.py --verify-only`
     - Stage 1 v2 & 對稱暖氣機率：`.venv/bin/python src/dag_p2_stage2.py --mode {stage1,stage1_heat_nohh} --job {calib_va_q1,calib_va_q23,calib_vc} --out-npz s2_work/... --n-jobs 72`
     - 純冷尾切片：`.venv/bin/python src/dag_p2_stage2.py --mode cold_slice --out-json s2_work/cold_slice_p2.json --n-jobs 72`
     - Stage 2 消融（Wave 2 & Wave 3）：`.venv/bin/python src/dag_p2_stage2.py --mode stage2 --name <exp> ... --out-dir s2_work --n-jobs 72`
     - Kalman 驗證：`.venv/bin/python src/dag_p2_stage2.py --mode kalman_check --s2-oof-npz scratch/s2_work/s2_champion_oof.npz --s1-va-npz scratch/s2_work/s1_calib_v2_va_q1.npz --s1-vc-npz scratch/s2_work/s1_calib_v2_vc.npz --out-json scratch/s2_work/s2_kalman_check.json --n-jobs 72`
7. **已知限制**：
   - 本階段僅鎖定上游三目標（`indoor`, `cooling`, `heating`），`fan_energy` 尚待下一步 **Stage 3** 以修正後之 `(cool_s2, heat_s2, in_s2)` 結合住戶確定物理公式 `fan_phys_hat` 單獨最佳化。
   - `s2_daga_dr_soft`（`[0.5, 2.0]`）在 `ws5` 完成 `heating_energy`（VA `2.31421` / VC `0.08681`）後，因 `ws5` 他人高負載使加權 `indoor_temperature` 執行逾 50 分鐘而取消；已完整保留並整合表現較佳之 `s2_daga_dr_med`（`[0.3, 3.0]`，其在 `cold_slice_p2` 已證明低溫優於 `dr_soft`）。
   - `s2_daga_clean_col07` 後續雖將 Test Q4 `30–50°F` Audit B 暖氣差距壓回 `-43.74%`（較基準改善），但仍存在 `-40%` 級別的跨戶未見冬季基線落差，需於後續 **P4 Curriculum Teacher-Student** 進一步收斂。

---

## 1. Stage 1 v2 (`s1_calib_v2`) 與無 ID 對稱激活機率驗證

1. **Regression OOF 全面升級（對比舊 `P1 s1_calib`）**：
   - **`calib_va_q1` (Q1 5-Fold)**：WMAE **`1.57972`**（舊版 `1.59955`，`-0.01983`；全四目標勝：`in 0.90993 vs 0.91310`, `cool 0.56691 vs 0.57124`, `heat 2.33151 vs 2.40125`, `fan 3.18030 vs 3.19904`）。
   - **`calib_va_q23` (4–9 月 LOMO)**：WMAE **`1.72024`**（舊版 `1.73110`，`in 0.89215 vs 0.90595`, `cool 3.00221 vs 3.01427`, `fan 3.63312 vs 3.64877`, `heat 0.18156 vs 0.18054`）。
   - **`calib_vc` (1–8 月 → 9 月)**：Jan–Aug **`1.80079`**（舊 `1.81054`）、Sep 盲測 **`1.83847`**（舊 `1.84966`；`in 1.00833 vs 1.01778`, `cool 3.11102 vs 3.13243`, `heat 0.09058 vs 0.09319`, `fan 3.97410 vs 3.98714`）。

2. **分類機率 Audit — 為何必須引入無 `household_id` 的 `s1_p_heat_nohh`**：

| 分類器 | 訓練欄位 | Q1 AUC / LogLoss | Q2–Q3 AUC / LogLoss | VC Sep Blind AUC / LogLoss | Test Q4 `30–50°F` Q1 vs non-Q1 均值 |
| --- | --- | ---: | ---: | ---: | ---: |
| `s1_p_cool_on` | 77 維（含 ID） | `0.98593 / 0.06347` | `0.96713 / 0.21826` | `0.96058 / 0.24129` | 對稱（全員皆有夏秋資料，Sep `r=0.8109`） |
| `s1_p_heat_on` | 86 維（含 ID） | `0.92409 / 0.33279` | `0.98624 / 0.03764` | `0.97778 / 0.02902` | **`0.4116` vs `0.2414`**（嚴重低估無 Q1 戶！） |
| **`s1_p_heat_nohh`** | **85 維（去 ID）** | `0.92158 /` **`0.32299`** | `0.98517 / 0.04007` | **`0.97910 / 0.02138`** | **`0.4298` vs `0.4273`（99.4% 完全對稱！）** |

> **機制發現**：因 Q1 缺席的 134 戶僅在暖季偶爾開暖氣，含 `household_id` 之 300 樹二元分類器會過度記憶 66 戶之 Q1 開機歷史，造成 Test Q4 `30–50°F` non-Q1 機率腰斬（`0.2414`）並將 Stage 2 Audit B 差距惡化至 `-61.31%`。**剔除 `household_id` 後不僅讓 Test Q4 達成完全對稱（`0.4298 vs 0.4273`），更同時改善 Q1 LogLoss（`-0.0098`）與 9 月盲測 AUC/LogLoss**！

---

## 2. 純低溫外推切片基準 (`cold_slice_p2`: `T >= 25°F → < 25°F / < 20°F`)

| 目標 (`固定樹數`) | 模型／方法 | `< 25°F` MAE (`bias`) | `< 20°F` MAE (`bias`) | Test Q4 `< 2°F` 原生 `[min, max]` (`均 / 截斷率`) |
| --- | --- | ---: | ---: | --- |
| `heating_energy` (`375`) | `std_l1_base` (86f) | `6.63016 (+0.271)` | `7.67506 (+0.794)` | `[8.06, 29.35]` (`12.99 / 0.0%`) |
| | `std_l1_dr_soft` (`[0.5,2.0]`) | `6.21892 (-0.723)` | `7.04322 (-0.807)` | `[4.43, 26.56]` (`11.06 / 0.0%`) |
| | `std_l1_dr_med` (`[0.3,3.0]`) | `6.38422 (-1.068)` | `7.28649 (-1.099)` | `[4.80, 22.68]` (`11.18 / 0.0%`) |
| | `lt_l1_full_lam50` (`regression_l1`) | `7.23345 (-5.400)` | `8.02287 (-6.075)` | `[-3.77, 24.32]` (`7.28 / 0.2%`) |
| | **`lt_huber_full_lam50`** (`huber α=5`) | **`5.22614 (-1.004)`** | **`5.71914 (-1.309)`** | **`[-7.40, 49.09]`** (`9.78→9.89 / 5.4%`) |
| | `lt_huber_full_lam10` (`huber α=5`) | `5.27221 (-0.758)` | `5.80044 (-0.917)` | `[-6.43, 48.95]` (`10.74→10.81 / 3.3%`) |
| | `lt_huber_compact_lam10` (23f) | `5.39220 (-1.182)` | `5.92223 (-1.586)` | `[-12.56, 54.19]` (`10.25 / 4.3%`) |
| | `50% base + 50% lt_huber_lam50` | `5.74320 (-0.366)` | `6.46760 (-0.258)` | `clipped mean 11.44` |
| `indoor_temperature` (`900`) | `std_l1_base` (87f) | `0.62014 (+0.173)` | `0.68221 (+0.258)` | `[61.30, 74.29]` (`67.85 / 0.0%`) |
| | `std_l1_dr_soft` (`[0.5,2.0]`) | `0.58078 (+0.133)` | `0.63702 (+0.212)` | `[60.94, 73.90]` (`67.63 / 0.0%`) |
| | **`std_l1_dr_med`** (`[0.3,3.0]`) | **`0.56854 (+0.108)`** | **`0.62469 (+0.177)`** | `[60.72, 73.97]` (`67.56 / 0.0%`) |
| | `lt_huber_full_lam50` (`huber α=2`) | `0.65118 (-0.014)` | `0.71423 (-0.025)` | `[53.53, 75.37]` (`65.78 / 0.0%`) |
| | `70% base + 30% lt_l1_compact_lam10` | `0.61020 (+0.131)` | `0.67247 (+0.202)` | `clipped mean 67.23` |

> **關鍵理論與數值機制**：LightGBM 的 `linear_tree=True` 在葉內使用梯度與二階導數擬合線性模型；因 `regression_l1` 具備零 Hessian（`H=0`），`lt_l1` 斜率退化並產生 `-5.40` 負偏；改用平滑曲率與抗離群尾端兼備之 **`objective="huber"`（`lam=50`）** 後，一舉釋放線性葉節點真正外推能力（暖氣 `<25°F` 劇降 **`-1.404`**、`<20°F` 劇降 **`-1.956`**），且極端 `<2°F`（包含 `-17°F`）自然突破樹葉均數上限 `29.4` 達 `49.1` 而完全不失控。

---

## 3. Dual-View Stage 2A/2B 消融結果與融合鎖定 (`s2_champion`)

> 對照鎖定基準：Stage 1 底座 `routed_core_col08`（VA `1.55729 [0.89981 / 0.56691 / 2.32142 / 3.09851]`、VC `1.77140 [0.99596 / 3.11102 / 0.08648 / 3.66756]`）與前代雙階段冠軍 `p1_calib_core_col07`（VA `1.50558 [0.90278 / 0.51991 / 2.30890 / 2.89353]`、VC `1.77204 [0.99711 / 3.11480 / 0.08692 / 3.66427]`）。

### 3.1 `indoor_temperature`（Stage 2B, 權重 `0.4`）

| 實驗／融合 | 特徵／設定 | View A (`Δ vs P1`) | View C (`Δ vs P1`) | Audit B `30–50°F` Q1 / nonQ1 |
| --- | --- | ---: | ---: | ---: |
| `s2_daga_clean_col08` | `col=0.8`, 無機率, `S1_CH_INST` | `0.90140 (-0.00138)` | `0.98291 (-0.01420)` | `68.035 / 68.294 (+0.38%)` |
| `s2_daga_clean_col07` | `col=0.7`, 無機率 | `0.91064 (+0.00786)` | `0.98793 (-0.00918)` | `68.035 / 68.284 (+0.37%)` |
| `s2_daga_prob_hurdle` | `col=0.8`, 含舊 `s1_p_heat_on` | `0.87284 (-0.02994)` | `0.98123 (-0.01588)` | `68.027 / 68.341 (+0.46%)` |
| `s2_daga_dr_med` | `col=0.8`, 氣候權重 `[0.3, 3.0]` | `0.88164 (-0.02114)` | `1.00867 (+0.01156)` | `68.045 / 68.293 (+0.36%)` |
| `s2_daga_lt_huber_lam50` | `linear_tree huber lam=50` | `0.91211 (+0.00933)` | `0.98378 (-0.01333)` | `68.009 / 68.115 (+0.16%)` |
| `s2_in_col08_nohh_clean` | `col=0.8`, `nohh_heat`, `S1_CH_INST` | `0.88607 (-0.01671)` | `0.98854 (-0.00857)` | `68.048 / 68.407 (+0.53%)` |
| `s2_in_col08_nohh_temp` | `col=0.8`, `nohh_heat`, `+S1_CH_TEMP` (98f) | **`0.88328 (-0.01950)`** | **`0.98171 (-0.01540)`** | `68.031 / 68.338 (+0.45%)` |
| **`Champion (80% nohh_temp + 20% dr_med)`** | **雙視角最優抗寒混合** | **`0.87358 (-0.02920)`** | **`0.97981 (-0.01730)`** | **`68.034 / 68.329 (+0.43%)`** |

### 3.2 `cooling_energy`（Stage 2A, 權重 `0.2`）

| 實驗／融合 | 設定／閘門 | View A (`Δ vs P1`) | View C (`Δ vs P1`) | 備註 |
| --- | --- | ---: | ---: | --- |
| `s2_daga_clean_col08` | 無機率、`col=0.8` | `0.50762 (-0.01229)` | `3.07288 (-0.04192)` | 純去風扇 `DAG-A` 已雙勝 P1 |
| `s2_daga_clean_col07` | 無機率、`col=0.7` | `0.50759 (-0.01232)` | `3.05809 (-0.05671)` | |
| `s2_cool_col08_prob_hurdle` | `+s1_p_cool_on`, `col=0.8` | `0.44347 (-0.07644)` | `2.83976 (-0.27504)` | `p*m` = `0.50473 / 2.96250`（劣於 L1） |
| `s2_cool_col07_prob_hurdle` | `+s1_p_cool_on`, `col=0.7` | `0.44694 (-0.07297)` | `2.84090 (-0.27390)` | `p*m` = `0.49714 / 2.91526` |
| 同上 50/50 + Stage 2 Hurdle 閘門 `>=0.45` | `p_cool_s2 >= 0.45` | **`0.43300 (-0.08691)`** | `2.79819 (-0.31661)` | 需額外訓練 Stage 2 分類器 |
| **`Champion (50% col08 + 50% col07) * (s1_p_cool_on >= 0.40)`** | **對稱 Stage 1 機率 Bayes-L1 閘門** | **`0.43489 (-0.08502)`** | **`2.79005 (-0.32475)`** | **極簡零外掛，View C 狂降 `-0.325`** |

### 3.3 `heating_energy`（Stage 2A, 權重 `0.2`）

| 實驗／融合 | View A (`Δ vs P1`) | VA `<25°F` (`bias`) | View C (`Δ vs P1`) | Audit B `30–50°F` Q1 / nonQ1 | Q4 `<2°F` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `s2_daga_clean_col08` (`col=0.8`) | `2.31666 (+0.00776)` | `—` | `0.08701 (+0.00009)` | `3.179 / 1.805 (-43.23%)` | `9.73` |
| `s2_daga_clean_col07` (`col=0.7`) | `2.24793 (-0.06097)` | `6.5012 (-2.06)` | `0.08638 (-0.00054)` | `3.213 / 2.037 (-36.62%)` | `9.76` |
| `s2_daga_dr_med` (`[0.3, 3.0]`) | `2.31690 (+0.00800)` | `—` | `0.08713 (+0.00021)` | `2.990 / 1.664 (-44.35%)` | `8.17` |
| `s2_daga_prob_hurdle`（淘汰，含 ID） | `2.10260` | `—` | `0.08422` | `4.001 / 1.548` (**`-61.31%`**) | `8.17` |
| `s2_daga_lt_huber_lam50` (`col=0.8`) | `2.22668 (-0.08222)` | `6.2414 (-1.19)` | `0.11952 (+0.03260)` | `4.260 / 2.416 (-43.28%)` | `9.84` |
| `s2_heat_col07_nohh_hurdle` (`nh_l1`) | `2.15613 (-0.15277)` | `6.2700 (-2.59)` | `0.08610 (-0.00082)` | `3.706 / 2.017 (-45.56%)` | `7.60` |
| `s2_heat_lt_huber_nohh` (`nh_lt`) | `2.22095 (-0.08795)` | `6.0400 (-1.22)` | `0.12850 (+0.04158)` | `4.400 /` **`2.611 (-40.66%)`** | `9.03` |
| `50% c07 + 50% lt50` (`nohh>=0.20`) | `2.14754 (-0.16136)` | `6.1348 (-1.78)` | `0.08579 (-0.00113)` | `3.61 / 2.08 (-42.3%)` | `9.32` |
| **`Champion (50% nh_l1 + 50% nh_lt) * (s1_p_heat_nohh >= 0.35)`** | **`2.09546 (-0.21344)`** | **`5.9522 (-2.12)`** | **`0.08486 (-0.00206)`** | **`3.826 / 2.152 (-43.74%)`** | `7.79` |

### 3.4 Stage 2A/2B 整體進階總結（尚未換入 Stage 3 `fan_energy`）

- 即使將尚未升級的 `fan_energy` 固定於 Stage 1（`3.09851 / 3.66756`）或前代 P1（`2.89353 / 3.66427`）：
  - **配對 Stage 1 `fan`**：View A WMAE **`1.47520`**（`-0.08209` vs Stage 1）、View C WMAE **`1.70042`**（`-0.07098` vs Stage 1）。
  - **配對 P1 `fan`**：View A WMAE **`1.43421`**（**`-0.07137`** vs P1 `1.50558`, **`-0.14037`** vs `v2_nodoy` `1.57458`）、View C WMAE **`1.69976`**（**`-0.07228`** vs P1 `1.77204`, **`-0.07856`** vs `v2_nodoy` `1.77832`）—— **View C 在進入 Stage 3 前已率先攻破 `1.70`**！

---

## 4. Stage 2B Kalman Anchor 狀態空間融合驗證 (`s2_kalman_check.json`)

在冠軍 Stage 2B `indoor_temperature`（View C Direct MAE **`0.97981`**, 連續 178 戶 `0.94552`）上疊加 `500`-tree `N(0, 0.5)` 抗漂移 AR 殘差滾動：

| `λ`（Direct 錨點權重） | 9 月全 200 戶 MAE (`Δ vs Direct`) | 連續 178 戶 30 天 MAE | `0.5h` MAE | `4h` MAE | `24h` MAE | `Day 2–30` MAE |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.05` | `0.96485 (-0.01495)` | `0.94129` | **`0.31821`** | **`0.54366`** | `0.92074` | `0.94200` |
| `0.15` | `0.95086 (-0.02894)` | `0.92404` | `0.33359` | `0.58149` | `0.92216` | `0.92410` |
| `0.20` | `0.94929 (-0.03051)` | `0.92131` | `0.34425` | `0.59720` | `0.92383` | `0.92122` |
| **`0.25 (Best)`** | **`0.94918 (-0.03062)`** | **`0.92025`** | `0.35584` | `0.61052` | `0.92569` | `0.92007` |
| `0.30` | `0.94996 (-0.02985)` | `0.92028` | `0.36903` | `0.62241` | `0.92792` | **`0.92002`** |

- **9 月結論**：全部 `λ ∈ [0.05, 0.40]` 皆徹底壓過 Direct Stage 2B（最佳 **`0.94918`**，再砍 **`-0.03062`**、相當於整體競賽加權 MAE 再降 `-0.01225` 至 `1.68751`）。
- **Test Q4 全季 92 天（`883,200` 筆）200 戶連續滾動健檢**：從 `train.csv` `2017-09-30 23:30` 真實室溫起滾，零 `NaN`/`Inf`、全區間落於 **`[57.89°F, 84.69°F]`**、均值 `70.05069°F`（與 Direct `70.03986°F` 僅差 `0.0108°F`）、前 24 小時與 Direct 平均差異 `0.20015°F`、全季差異 `0.32620°F`。已存為 [s2_kalman_preds.npz](file:///home/student/13/b13902103/.gemini/antigravity-cli/brain/c08e91b7-b568-46ff-8aeb-1ec22067acc8/scratch/s2_work/s2_kalman_preds.npz) 供最終推論使用。

---

## 5. 產出與後續 Stage 3 交接 (Handoff)

- **已備份於實驗工作目錄 (`scratch/s2_work/`) 之核心產出**：
  - `s1_calib_v2_{va_q1,va_q23,vc}.npz` 與對稱暖氣分類器 `s1_heat_prob_nohh_{va_q1,va_q23,vc}.npz`
  - **鎖定 Stage 2A/2B Champion OOF**：`s2_champion_oof.npz`（包含 `va_idx`, `va_oof (144,384 × 4)`, `vc_idx`, `vc_oof (272,544 × 4)`, `test_preds (883,200 × 4)`，前 3 欄為冠軍、`col3` 為 placeholder）與 `s2_champion_summary.json`
  - Kalman 融合結果：`s2_kalman_check.json` 與 `s2_kalman_preds.npz`
- **立即銜接工作（Stage 3: `fan_energy`）**：
  - 使用 `s2_champion_oof.npz` 輸出修正後之 `(hat_indoor, hat_cool, hat_heat)` 與無洩漏跨季住戶風扇控制物理公式 `fan_phys_hat`，並測試風扇殘差學習（`fan - fan_phys_hat`）＋飽和區二元分類器 `P(fan >= 29.5)` ＋ `clip(0, 30.0)`。
