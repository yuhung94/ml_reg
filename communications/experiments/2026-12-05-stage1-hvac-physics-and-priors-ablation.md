# Stage 1 HVAC 領域物理特徵與無洩漏 Q2–Q3 先驗 Dual-View 消融實驗

- **日期**：2026-12-05
- **分支**：`exp/hvac-dag-p2`（從 `master` `cf4a9ef` 開立）
- **狀態**：已完成（Champion `routed_core_col08` 雙視角強勢通過 Dual-View Gate，準備進入 Stage 2A/2B/3）
- **實驗程式**：
  - 模組化特徵與 LOMO 無洩漏先驗：[src/hvac_stage1_features.py](../../src/hvac_stage1_features.py)
  - Dual-View TAES 消融＋分目標路由＋Audit B 檢驗：[src/stage1_ablation.py](../../src/stage1_ablation.py)

---

## 0. 實驗設定與可重現資訊（依 AGENTS.md）

1. **實驗目的**：
   - 依循「Stage 1 → 4 有序最佳化架構」，在進入 P2 低溫外推與 Stage 2/3 串接之前，先將基於真實 **HVAC 熱力與控制領域知識** 的 5 組純外生特徵（共 35 維）與 2 組嚴格 **Leave-One-Month-Out (LOMO) 無洩漏 Q2–Q3 住戶目標先驗**（共 18 維）進行系統性單組與組合消融；
   - 以鎖定底座 `v2_nodoy_reg`（62 維，無單調 `dayofyear`，LB `1.84887`）為基準，驗證哪些特徵組能同時通過 **View A (`region_load_viewA`) + View C (`sep_forward`) 雙視角門檻**，並檢視其對 Test Q4 `30–50°F` 134 無 Q1 戶暖氣預測落差（Audit B）的影響。
2. **資料來源與範圍**：
   - `data/raw/train.csv`（`1,315,200` 筆，200 戶，2017-01-01 至 2017-09-30）與 `data/raw/test.csv`（`883,200` 筆，200 戶，2017-10-01 至 2017-12-31）。
3. **前處理與特徵定義**：
   - **底座 `base_v2`（62 維）**：`build_v2_nodoy_base`，沿用 `build_v2_features` 之 `all_v2` 並嚴格剔除單調 `dayofyear`。
   - **5 組 HVAC 領域物理外生特徵（35 維，皆於 `household_id` 連續 30 分鐘段落內計算，零目標接觸）**：
     1. **`G_rc_deg` (10 維，1-RC 圍護濾波＋正向度時)**：`out_ewm_{6h,24h,48h}`（`halflife = 8.32, 33.27, 66.54` 步）、`out_minus_ewm{24,48}`、`hdh_pos = max(0, heat_delta)`、`cdh_pos = max(0, cool_delta)`、`{hdh,cdh}_24h_mean`（48 步滾動平均）、`hdh_ewm_24h`。
     2. **`G_solar_dtr` (5 維，日照晴陰 DTR 代理與鋒面趨勢)**：`outdoor_24h_range`、`outdoor_pos_in_24h`、`solar_daylight_wt = max(0, sin(pi * clip(local_solar_hr-6, 0, 12)/12))`、`solar_gain_proxy = DTR * daylight_wt`、`outdoor_48h_trend = out_ewm_6h - out_ewm_48h`。
     3. **`G_smart_rec` (9 維，ecobee 預熱/預冷與離家低設定)**：`{cool,heat}_sp_lead_{3,4}`（1.5h, 2h 前瞻）、`steps_until_sp_change`（段落內 `bfill` 距下次跳變步數，上限 48）、`next_{heat,cool}_sp_jump_2h`（未來 1..4 步最大振幅有號跳變）、`heat_sp_low_24h_frac`（`<=62°F` 24h 佔比）、`cool_sp_high_24h_frac`（`>=80°F` 24h 佔比）。
     4. **`G_psychro` (6 維，濕空氣熱力學與潛熱負載)**：`outdoor_dewpoint_f`（Magnus 公式）、`outdoor_humidity_ratio`（g/kg）、`outdoor_enthalpy`（濕空氣焓值 kJ/kg）、`dewpoint_minus_cool_sp`、`outdoor_hum_{6h,24h}_mean`。
     5. **`G_balance` (5 維，熱泵平衡點分段折線與低溫二次斜率)**：`cold_hinge_{45,35,20} = max(0, T_th - OutTemp)`、`hot_hinge_80 = max(0, OutTemp - 80)`、`heat_delta_pos_sq = max(0, heat_delta)^2 / 100`。
   - **2 組 LOMO 無洩漏 Q2–Q3 住戶目標先驗（18 維，`build_leakfree_hh_priors`）**：
     - 嚴格隔離池設計：View A 僅允許 `{4..9}` 月、View C 僅允許 `{4..8}` 月（斷言完全不碰 Q1 `<=3` 與 9 月）；暖季訓練列採 Leave-One-Month-Out（剔除自身月份 `m`），Q1 / 9 月 / Test Q4 評估列採全允許池統計。未達最低觀測筆數門檻維持 `NaN` 由 LightGBM 原生處理：
     - **`P_fan_equip` (8 維)**：`pr_off_fan_{mean,med,zero_rate,30_rate}`（`n_off>=20`）、`pr_off_fan_sched_med`（依 `(hh, Schedule)` 最低 20 筆中位數，退避 `pr_off_fan_med`）、`pr_cool_fan_overrun`（`n_cool>=10`）、`pr_has_cool_2stage`、`pr_heat_fan_zero_rate`（`n_heat>=10`）。
     - **`P_thermal_load` (10 維)**：`pr_in_minus_{hsp,csp}_med`、`pr_in_pos_db_med`、`pr_in_minus_out_off_med`、`pr_in_resid_std`、`pr_cool_on_rate_hot`、`pr_cool_per_deg`、`pr_rc_a_out`（OFF 連續步 ridge=50 估建物導熱係數）、`pr_heat_chilly_{mean,on_rate}`（`heat_delta>10, n>=15`）。
4. **模型與超參數設定**：
   - LightGBM `4.6.0` `objective="regression_l1"`, `learning_rate=0.05`, `num_leaves=31`, `subsample=0.8`, `subsample_freq=1`, `force_col_wise=True`, `random_state=42`，`colsample_bytree` 預設 `0.8`（Wave 2 對照 `0.7`），目標相關早停 TAES `{(2000,50), (400,0), (2000,50), (2000,50)}`；未列參數沿用 LightGBM 4.6.0 預設，能量截斷 `>= 0`。
5. **驗證與評分方式**：
   - 雙視角驗證：`region_load_viewA`（8 氣候區分層 5 折 Q1）與 `sep_forward`（1–8 月 → 9 月），指標為競賽加權 MAE（0.4 室溫 + 0.2×3 耗能）。
6. **執行環境與代表指令**：
   - 分散執行於 `ws1`–`ws6`（Dual Xeon 8352V，144 logical CPUs / 755 GiB RAM），每機單一 `OMP_NUM_THREADS=72 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` 行程：
     - 驗證矩陣與無洩漏斷言：`.venv/bin/python src/stage1_ablation.py --verify-only --out-dir s1_ablate_out`
     - Wave 1（`ws1`–`ws6` 平行）：`... --variants base_v2,plus_rc_deg` 等（`ws1, ws6` 加 `--check-test-gap`）
     - Wave 2 冠軍（`ws1`, `9m26s`）：`ssh ws1 "cd /var/tmp/b13902103/ml_reg && OMP_NUM_THREADS=72 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src .venv/bin/python src/stage1_ablation.py --variants NONE --custom-groups 'routed_core_col08::indoor_temperature=G_rc_deg+G_smart_rec+G_psychro;cooling_energy=G_smart_rec+G_psychro;heating_energy=G_rc_deg+G_smart_rec+G_balance;fan_energy=none' --out-dir s1_ablate_out --colsample 0.8 --check-test-gap --n-jobs 72"`
7. **已知限制**：本實驗僅針對 **Stage 1（純外生基準層）** 做特徵與路由消融，尚未加入先前 `P1`/`DAG-A` 跨目標特徵與 P2 低溫密度比加權；另外純外生 Stage 1 的 Test Q4 `30–50°F` 134 無 Q1 戶暖氣低估問題（Audit B）仍存在（`-42.8% ~ -45.3%`），須留待後續 P2/P4 處理。

---

## 1. Wave 1：單組物理與先驗消融結果（10 組完整對照）

| 實驗組 (`colsample=0.8`) | View A WMAE (`ΔVA`) | VA 分目標變化 (`室溫 / 冷氣 / 暖氣 / 風扇`) | View C WMAE (`ΔVC`) | VC 分目標變化 (`室溫 / 冷氣 / 暖氣 / 風扇`) | VA fold std |
| --- | ---: | --- | ---: | --- | ---: |
| `base_v2` (62特, 對齊鎖定底座) | `1.57458` (`+0.00000`) | `0.9062 / 0.5712 / 2.3909 / 3.0985` | `1.77832` (`+0.00000`) | `1.0021 / 3.1324 / 0.0875 / 3.6676` | `0.1536` |
| **`plus_rc_deg`** (+RC濾波/度時) | **`1.56426 (-0.01032)`** | **`-0.0072` / `+0.0020` / `-0.0296` / `-0.0096`** | `1.78286 (+0.00454)` | `-0.0009 / -0.0025 / -0.0006 / +0.0276` | `0.1646` |
| `plus_solar_dtr` (+日照DTR) | `1.59149 (+0.01691)` | `+0.0032 / -0.0005 / -0.0093 / +0.0880` | `1.78902 (+0.01070)` | `-0.0020 / +0.0070 / -0.0006 / +0.0511` | `0.1541` |
| **`plus_smart_rec`** (+預熱前瞻) | **`1.57380 (-0.00078)`** | **`-0.0098` / `-0.0079` / `-0.0235` / `+0.0470`** | `1.78389 (+0.00557)` | `+0.0004 / -0.0354 / -0.0006 / +0.0630` | `0.1767` |
| **`plus_psychro`** (+露點焓值) | `1.58294 (+0.00836)` | **`-0.0041` / `-0.0063` / `-0.0050` / `+0.0613`** | `1.78933 (+0.01101)` | **`-0.0059`** / `+0.0050 / -0.0006 / +0.0625` | `0.1581` |
| **`plus_balance`** (+熱泵折線) | `1.58905 (+0.01447)` | `+0.0137 / -0.0078` / **`-0.0313`** / `+0.0840` | `1.78157 (+0.00325)` | `+0.0014 / +0.0012 / -0.0006 / +0.0128` | `0.1594` |
| `plus_all_exog` (+全35維物理) | `1.57669 (+0.00211)` | `+0.0170 / +0.0024 / -0.0105 / -0.0155` | **`1.77572 (-0.00260)`** | **`-0.0135 / -0.0306 / -0.0001`** / `+0.0447` | `0.1578` |
| `plus_priors_fan` (+風扇先驗) | `1.58953 (+0.01495)` | `+0.0041 / +0.0007 / -0.0085 / +0.0742` | `1.81743 (+0.03911)` | `+0.0158 / +0.0171 / -0.0006 / +0.1475` | `0.1373` |
| `plus_priors_thermal` (+熱先驗) | `1.59779 (+0.02321)` | `+0.0341 / +0.0005 / -0.0037 / +0.0511` | `1.79926 (+0.02094)` | `+0.0071 / -0.0278 / -0.0006 / +0.1189` | `0.1542` |
| `plus_all_priors` (+全18維先驗) | `1.59249 (+0.01791)` | `+0.0177 / +0.0035 / -0.0226 / +0.0731` | `1.81653 (+0.03821)` | `+0.0035 / -0.0288 / -0.0004 / +0.2133` | `0.1520` |

### Wave 1 兩大關鍵機制結論（解釋為何不能「所有特徵大鍋炒」）

1. **淘汰結論 1 — LOMO 目標先驗 (`P_fan_equip`, `P_thermal_load`) 禁止直接塞入 Stage 1 GBDT**：
   - `plus_priors_fan` 與 `plus_priors_thermal` 在雙視角全面退步（VA `+0.015~+0.023`、VC `+0.021~+0.039`），其中對 **`fan_energy` 傷害尤其慘重（`+0.074` 至 `+0.213`）**；Audit B Test Q4 `30–50°F` 暖氣落差反而從 `base_v2` 的 `-42.76%` 惡化為 **`-48.21%`**。
   - **成因診斷**：樹模型取得高相關的靜態住戶目標常數特徵後，會以 LOMO 暖季代理分數取代穩健的 `household_id` 與即時氣象分裂；由於 Q1 沒有 LOMO 變化而 Q2–Q3 有、且跨季節設定偏移造成代理值噪聲，反而在跨月與跨戶評估上造成嚴重過擬合與 `household_id` 分裂替代。因此**住戶風扇指紋應保留於 Stage 3 透過確定物理公式 `fan_phys_hat` 介入，不再當作 Stage 1 自由分裂欄位**。
2. **結構發現 2 — 「統一特徵集」被 `fan_energy` 嚴重稀釋，「分目標特徵路由」才是正解**：
   - 幾乎每一組真正的 HVAC 物理特徵都穩健改善了 `indoor`、`cooling` 或 `heating`：
     - **`G_rc_deg`**：VA 暖氣 **`-0.0296`**、室溫 **`-0.0072`**，VC 室溫/冷氣/暖氣三項亦微降；
     - **`G_smart_rec`**：VA 室溫 **`-0.0098`**、冷氣 `-0.0079`、暖氣 `-0.0235`，VC 冷氣更是全場最大單步改善 **`-0.0354`**；
     - **`G_psychro`**：VA 室溫 `-0.0041`、冷氣 `-0.0063`、暖氣 `-0.0050`，VC 室溫 **`-0.0059`**；
     - **`G_balance`**：VA 暖氣創全場最大單組降幅 **`-0.0313`**（且不傷 VC 暖氣 `-0.0006`）；
     - 唯有 **`G_solar_dtr`** 對室溫/冷氣增益不明顯且高幅傷害風扇（`+0.051~+0.088`），予以剔除。
   - 相反地，把任何環境／設定前瞻特徵塞給 **Stage 1 `fan_energy`** 都會把 VC 風扇拉壞 `+0.028 ~ +0.088`！因此 Wave 2 鎖定 **「分目標路由 (`fan_energy = base_v2`)」** 正面對決 **「統一特徵」** 與 `col=0.8 vs 0.7`。

---

## 2. Wave 2：分目標路由 vs 統一特徵 / 正則化比較（5 組）

| 實驗組 | 各目標欄位路由 (`in / cool / heat / fan`) | `col` | View A WMAE (`ΔVA`) | VA 分目標變化 (`Δin / Δcool / Δheat / Δfan`) | View C WMAE (`ΔVC`) | VC 分目標變化 (`Δin / Δcool / Δheat / Δfan`) |
| --- | --- | ---: | ---: | --- | ---: | --- |
| **`routed_core_col08`** | **`in: RC+SR+Psy` / `cool: SR+Psy` / `heat: RC+SR+Bal` / `fan: none`** | **`0.8`** | **`1.55729 (-0.01729)`** | **`-0.0064 / -0.0043 / -0.0694 / 0.0000`** | **`1.77140 (-0.00692)`** | **`-0.0061 / -0.0214 / -0.0010 / 0.0000`** |
| `routed_lean_col08` | `in: RC+SR` / `cool: SR+RC` / `heat: RC+SR+Bal` / `fan: none` | `0.8` | `1.56535 (-0.00923)` | `+0.0094 / +0.0045` / **`-0.0694`** / `0.0000` | `1.77228 (-0.00604)` | **`-0.0080`** / `-0.0133 / -0.0010 / 0.0000` |
| `routed_core_col07` | 同 `routed_core` | `0.7` | `1.58452 (+0.00994)` | `+0.0012 / +0.0049 / -0.0235 / +0.0657` | `1.78575 (+0.00743)` | **`-0.0105`** / `+0.0023 / -0.0007 / +0.0564` |
| `unified_rc_sr_col07` | 全四目標 `RC+SR`（統一無路由對照） | `0.7` | `1.58045 (+0.00587)` | **`-0.0109 / -0.0120`** / `-0.0120 / +0.0749` | `1.78299 (+0.00467)` | **`-0.0113`** / `-0.0054 / -0.0006 / +0.0520` |
| `routed_allexog_nofan_col07` | 全 5 外生組 → `in/cool/heat`, `fan=none` | `0.7` | `1.58575 (+0.01117)` | **`-0.0068 / -0.0067`** / `+0.0104 / +0.0657` | `1.78304 (+0.00472)` | **`-0.0152`** / `-0.0024 / -0.0001 / +0.0564` |

### 核心判讀與 Test Q4 Audit B 追蹤

1. **`routed_core_col08` 壓倒性奪冠（4/4 目標雙視角零退步，且雙邊全面淨勝）**：
   - **View A** 單靠 Stage 1 外生層就由 `1.57458` 狠砍 **`-0.01729`** 至 **`1.55729`**（其中暖氣合併 `G_rc_deg + G_smart_rec + G_balance` 後展現強力加乘效應，單目標直降 **`-0.06944`**，室溫破 0.90 達 `0.89981`）；
   - **View C** 由 `1.77832` 穩降 **`-0.00692`** 至 **`1.77140`**（9 月 `heating_energy` 早停也從 `1` 棵樹活化為 `16` 棵樹，冷氣 `-0.02141`、室溫 `-0.00610`——甚至已直接勝過先前的 P1 雙階段 `1.77204`！）。
   - 與 `routed_lean_col08` 相比，**加入濕空氣潛熱特徵 `G_psychro` 在雙視角均淨勝**（VA 總分 `-0.00806`、VC `-0.00088`，顯著挽救了 `indoor` 與 `cooling`），證實了潛熱除濕（DewPoint / Enthalpy / RH 滑動）對夏秋冷季的真實貢獻。
   - 與統一無路由組 `unified_rc_sr_col07`（VA `1.58045` / VC `1.78299`）及 `col=0.7` 的 `routed_core_col07`（VA `1.58452` / VC `1.78575`）相比，`col=0.8` 保留住 Stage 1 核心基線分裂密度（在 `col=0.7` 下連不加特徵的 `base_v2 fan` 都會退步 `+0.056~+0.066`）。
2. **Audit B Test Q4 (`30–50°F`) Q1-66 vs 無 Q1-134 暖氣預測對比**：
   - `base_v2`：`3.074 vs 1.760`（`-42.76%`）；
   - `routed_core_col08`：`3.217 vs 1.759`（`-45.31%`）：物理特徵讓已觀測冬季之 Q1 戶在冷天預測出更充足（更少負偏）的暖氣負載 (`+0.143`)，但也證實了**「僅靠外生特徵與 LOMO 暖季代理皆無法自動校準未見冬季的 134 戶暖氣基準」**，這項系統性缺口將留待後續 Stage 2/3 完成後透過 **P2（低溫密度比權重、`linear_tree`）＋ P4（Curriculum Teacher-Student）** 正面解決。

---

## 3. 下一步建議（Go / No-Go 定論）

- **Stage 1 Go 結論**：正式鎖定 **`routed_core_col08`** 作為新版 Stage 1 OOF (`s1_calib_v2`) 產生器！
- **緊接執行的下階段動作（依 `exp/hvac-dag-p2` 分支藍圖）**：
  1. 以 `routed_core_col08`（視角零洩漏校準切分）產出強化版 Stage 1 OOF（特別提供更準確的 **`s1_indoor: VA 0.89981 / VC 0.99596`** 與 **`s1_cool/heat`**）；
  2. 立即推進 **Stage 2A（`s1_indoor → cooling/heating` + 零膨脹 Hurdle + P2 冷尾密度比／`linear_tree`）** 與 **Stage 2B（`s1_cool/heat → indoor` + View C/Test Kalman Anchor）**；
  3. 再推進 **Stage 3（以改良版 `cool_s2/heat_s2` 搭配確定住戶物理公式 `fan_phys_hat` 進行風扇殘差學習）**。
