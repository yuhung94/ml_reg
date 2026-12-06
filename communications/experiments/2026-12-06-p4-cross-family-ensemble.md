# 實驗紀錄：P4 精簡版跨家族異質模型訓練、Kalman v2 重錨定與 Per-Target Ensemble

- **實驗日期**：2026-12-06
- **Git 分支**：`exp/hvac-dag-p2`
- **相關程式**：
  - [src/p4_features.py](../../src/p4_features.py)（無洩漏表格式特徵與對稱時序張量建構器）
  - [src/p4_gbdt_models.py](../../src/p4_gbdt_models.py)（單一配置 CatBoost 與 XGBoost 四目標訓練與 checkpoint）
  - [src/p4_pytorch_seq.py](../../src/p4_pytorch_seq.py)（對稱多目標 Dilated 1D-CNN + Bi-GRU 時序模型）
  - [src/p4_ensemble.py](../../src/p4_ensemble.py)（24 個 Kalman v2 booster 快取、四家族基準評測、分目標單純形融合與 CSV 驗證匯出）
- **前置鎖定基準**：P3 Wave 1–2 LightGBM Champion（[2026-12-06-p3-kalman-v2-symmetry-and-pseudo-gate.md](2026-12-06-p3-kalman-v2-symmetry-and-pseudo-gate.md)）：
  - **View A** (`region_load_viewA`)：`1.31593`（`in 0.78504`, `cool 0.43148`, `heat 2.08730`, `fan 2.49077`）
  - **`VA_SM`** (`summer_masked`)：`1.39942`（`in 0.80656`, `cool 0.43148`, `heat 2.28441`, `fan 2.66808`）
  - **View C** (`sep_forward`)：`1.63430`（`in 0.93696`, `cool 2.76229`, `heat 0.08422`, `fan 3.45106`）
  - **Kaggle Public LB**：**`1.59451`**（Ref `59429454`）

---

## 1. 實驗目的與工程紀律

1. **導入真正正交的跨家族誘導偏置**：P3 Wave 3 已證明同家族（LightGBM → LightGBM）偽標籤無法克服軸對齊樹切分同質化問題；依 **P3 Fallback Policy**，本階段先導入 **CatBoost（對稱遺忘樹 + 原生有序目標統計）**、**XGBoost（depth-wise `hist` 直方圖正則樹）** 與 **PyTorch 1D-CNN + Bi-GRU（無住戶 ID 對稱連續時序架構）**，與 P3 LightGBM 構成 4 家族 Ensemble。
2. **嚴格執行精簡單一配置紀律**：吸取 P3 Wave 3 展開 110 模型之教訓，每個新家族僅以**單一乾淨架構／超參數配置**完整跑完 `View A`、`VA_SM`、`View C` 與 Test Q4；特徵工程視圖與 `24` 個 Kalman v2 `ΔT` booster 明確快取於硬碟避免重複訓練。
3. **為 P5 建立有效跨家族分歧度量（`q4_cross_std`）**：檢視四家族於 Test Q4 整體及實際啟動時段（`mean_te > 0.05`）之預測標準差，作為後續評估是否啟動 P5 Cross-Family Pseudo-Labeling 的量化依據。

---

## 2. 資料來源、驗證架構與特徵工程

- **資料來源與切分**：
  - `data/raw/train.csv`（`1,315,200` 列，2017 Jan–Sep，200 戶；四目標各含少量天然缺失值：`VA` 評估子集 `144,384` 列各含 `461` 筆 `NaN`、`VC` 評估子集 `272,544` 列各含 `217` 筆 `NaN`）與 `data/raw/test.csv`（`883,200` 列，2017 Oct–Dec Q4，200 戶），建構跨邊界外生週期特徵時暫時串接為 `2,198,400` 列（不含任何目標值接觸）。
  - 競賽評分指標為 **Weighted MAE**：`w = [0.4, 0.2, 0.2, 0.2]` 對應 `[indoor_temperature, cooling_energy, heating_energy, fan_energy]`。
  - **三視角驗證與冷季審計**：完全對齊 P3 之 `View A`（`region_load_viewA` 5-fold）、`VA_SM`（`val_hh` Jan–May 全遮罩 5-fold，模擬 89 戶 Jun–Sep 住戶）、`View C`（9 月盲測）及 Test Q4 Audit B（`30–50°F` Q1-66 vs NQ1-134 差距）與 `< 2°F`（`7,848` 筆）極寒均值檢核。

### 2.1 表格式跨家族共用特徵（[src/p4_features.py](../../src/p4_features.py) `build_gbdt_target_data`）

| 目標 | 欄位數 | 特徵與上游閘門／路由組合（零洩漏 OOF 對齊） | CatBoost / XGBoost 前處理 |
| :--- | :---: | :--- | :--- |
| **`indoor_temperature`** | `133` | `routed_exog["indoor_temperature"]` + `daga_in_temp` (`nohh_heat` Stage 2 derived) + 全部 `35` 欄週期重置特徵 (`E1_COLS + E2_COLS + E3_COLS + E4_COLS`)；跨 `VA / VA_SM / VC / Test` 同構（含住戶欄位，再交由 `CachedKalmanV2Runner` 依 `0.3*whh + 0.7*nohh` 對稱錨定） | `prep_for_catboost`: 類別轉字串並以 `"__MISSING__"` 補缺，數值 `float32`。<br>`prep_for_xgboost`: 同一 fold 內 `[xf, xv, xv_es, xte]` 對齊完全一致之 `CategoricalDtype` 與 `"__MISSING__"`，`float32` |
| **`cooling_energy`** | `110` | `routed_exog["cooling_energy"]` + `daga_clean` + `E1_COLS + E2_COLS + ["prev_float_steps", "prev_float_cum_drift"]`；推論期依 `s1_p_cool_on >= 0.40` 閘門歸零（ensemble 階段再掃描 `tau_cool ∈ {0.35, 0.40, 0.45}`） | 同上 |
| **`heating_energy`** | `nohh`: `105`<br>`whh`: `115` | 雙分支訓練：<br>• **`nohh`（對稱分支）**：以 `make_symmetric_nohh_df` 移除 `household_id` 與 `10` 個住戶指紋並將 `55` 個 `custom_*` 折疊為 `__CUSTOM__`（新增 `climate_region`），且以對稱 Stage 1 `s1_heat_nohh_pure` 分別重建 `VA / VA_SM / VC` 無洩漏 `d_*_sym` + `E1 + E3 + float`。<br>• **`whh`（個人化分支）**：保留住戶路由特徵與 `d_*_sym + E1 + E3 + float`。<br>兩支依各折 `fit_idx`（Test 用全 train）正暖氣筆數 `N_hpos(h)` 執行 `EB (K_EB=150, tau=0.40)` 融合 | 同上 |
| **`fan_energy`** | `wp`: `89`<br>`np`: `85` | 將 P3 上游 `(kalman_v2 室溫, P2.5 冷氣, sym_heat 暖氣)` 代入 `_build_s3_derived`：<br>• **`resid` 頭（`89` 欄）**：`build_v2_nodoy_base` + `CORE_S3_COLS + TEMPORAL_S3_COLS + PHYS_S3_COLS`，以 `y - fan_phys` 訓練物理殘差；<br>• **`direct` 頭（`85` 欄）**：移除 `PHYS_S3_COLS` 直接擬合；<br>以 `0.70*resid + 0.30*direct` 結合雙峰邊界分類器（`P_pos < 0.20 → 0`, `P_sat30 >= 0.65 → 30`）與 `0.25m` 刻度四捨五入 | 同上 |

### 2.2 PyTorch 嚴格對稱序列張量（[src/p4_features.py](../../src/p4_features.py) `_build_symmetric_seq_table` / `build_pytorch_sequence_inputs`）

- 依 `(household_id, timestamp)` 排序並以相鄰時間差 `Δt = 30m` 切出各戶連續時序片段（**完全不含 `household_id`、不含 `10` 個指紋、不含真實目標 lag**），片段內少數外生缺失值僅做 segment-wise `ffill → bfill → median`。
- **連續特徵（`28` 維）**：
  1. 基礎氣象與設定點（`9`）：`Outdoor_Temperature`, `Outdoor_Humidity`, `Indoor_CoolSetpoint`, `Indoor_HeatSetpoint`, `deadband`, `mid_sp = 0.5*(CSP+HSP)`, `cool_delta = Out - CSP`, `heat_delta = HSP - Out`, `out_minus_mid = Out - mid_sp`；
  2. 多尺度熱慣性差（`4`）：segment 內 `ewm(halflife=8.32)`（約 6h）、`ewm(33.27)`（約 24h）、`ewm(66.54)`（約 48h）分別與 `Outdoor_Temperature` 之差，及 `ewm_24h - mid_sp`；
  3. 局部氣象與排程動態（`7`）：`ΔOut(+1, +2 steps, -1 step forward)`, `ΔCSP(±1 step)`, `ΔHSP(±1 step)`；
  4. 週期時間編碼（`4`）：日小時與星期之 `sin/cos`；
  5. 上游無洩漏對稱物理輸入（`4`）：`s1_p_cool_on`, `s1_p_heat_nohh`, `s1_heat_nohh`, `fan_phys`（其中 `VA_SM` 獨立使用 `vasm_q1_oof` 與 `fp_vasm_full`，`View C` 嚴格僅在 `train` 內部建表不接觸 `test`）。
- **離散 Embedding（`2` 維）**：折疊為 `6` 類之 `Schedule`（`nn.Embedding(6, 8)`）與 `8` 類 `climate_region`（`nn.Embedding(8, 8)`）。
- **物理 Anchor（`4` 維）**：`[mid_sp, 0.0, s1_heat_nohh, fp]`，供網路直接學習相對於物理錨點之時序殘差。

---

## 3. 模型架構、明確超參數、預設值註記與除錯修正

- **套件環境**：Python `3.12.16` (`.venv/bin/python`)、`lightgbm==4.6.0`、`catboost==1.2.10`、`xgboost==3.4.1`、`torch==2.15.0+cpu`、`scikit-learn==1.6.0`、`scipy==1.18.1`、`pandas==2.2.3`、`numpy==2.1.3`。

| 家族 | 明確設定之超參數 | 未設定而沿用函式庫預設之關鍵項目 |
| :--- | :--- | :--- |
| **LightGBM（P3 + Kalman v2）** | 見 P3 紀錄（Direct P2.5 `hard_ep_reset` ＋ Kalman v2 `kal_blend_p25ep w30@0.30` ＋ `EB_K150_tau40` ＋ `p3_mix50_roll`） | `_fit_kalman_dt_model`: `min_child_samples=20`, `max_depth=-1`, `reg_alpha/lambda=0.0` 等沿用 LightGBM `4.6.0` 預設 |
| **CatBoost (`CatBoostRegressor`)** | `loss_function="MAE"`, `eval_metric="MAE"`, `iterations=2200 [in] / 1500 [cool, heat, fan_direct] / 1000 [fan_resid]`, `learning_rate=0.05`, `depth=7` (`6` for `heating sym_nohh`), `l2_leaf_reg=5.0`, `random_strength=1.0`, `rsm=0.7`, `border_count=128`, `early_stopping_rounds=100`, `use_best_model=True`, `thread_count=n_jobs`, `random_seed=42+fold_i` | `grow_policy=None` (`SymmetricTree`), `bootstrap_type=None`, `subsample=None`, `min_data_in_leaf=None`, `leaf_estimation_iterations=None`, `one_hot_max_size=None` 等沿用 CatBoost `1.2.10` 預設 |
| **XGBoost (`XGBRegressor`)** | `objective="reg:absoluteerror"`, `eval_metric="mae"`, `tree_method="hist"`, `enable_categorical=True`, `max_cat_to_onehot=8`, `max_cat_threshold=32`, `max_bin=256`, `n_estimators=2200/1500/1000`, `learning_rate=0.04`, `max_depth=7` (`6` for `sym_nohh`), `min_child_weight=50`, `subsample=0.8`, `colsample_bytree=0.7`, `reg_lambda=5.0`, `reg_alpha=1.0`, `early_stopping_rounds=100`, `n_jobs=n_jobs`, `random_state=42+fold_i` | `grow_policy` (`depthwise`), `gamma`, `colsample_bylevel`, `colsample_bynode`, `max_leaves` 等沿用 XGBoost `3.4.1` 預設 |
| **PyTorch (`HVACSeqNet`)** | `Linear(28+16, 96)+LN+GELU` → `4× DilatedResBlock(h=96, d=1,2,4,8, k=3, drop=0.1)` → `2-layer Bi-GRU(h=48×2, drop=0.1)` → `LN(h + h_g) → Linear(96, 4)` + 線性 anchor；`epochs=10`, `batch_size=128`, `win_len=192`（96h）, `stride=128`, `AdamW(lr=2.5e-3, weight_decay=1e-4)`, `CosineAnnealingLR(eta_min=1e-4)`, `clip_grad_norm_(1.0)`, `_masked_wmae_loss(w=[0.4,0.2,0.2,0.2])`, stitching floor `0.15 + 0.85*sin(u)`，標準化嚴格僅 fit 該折 `fit_segments` | 權重初始化、AdamW `betas=(0.9, 0.999)` / `eps=1e-8`、`LayerNorm` `eps=1e-5` 沿用 PyTorch `2.15.0+cpu` 預設 |

### 開發與融合過程中修正之關鍵問題
1. **PyTorch `dead-softplus` 暖氣梯度凍結修正**：首版對 `heating_energy` 使用 `F.softplus(raw - 2.0)` 配純 L1 Loss 與預設 `0.0` anchor；因訓練集中 `heating` 約 85% 為零，初期負梯度將 logit 壓至 `-6` 區間造成梯度消失（`heating` 卡死 `2.9254`、`HeatAuditB ~0.0009`）。修正為改用 `anchors[..., 2] = s1_heat_nohh`、訓練期輸出改為純線性 `anchor + residual`（僅於 `_predict_windows` 評測時截斷非負，如 `heating >= 0`），成功釋放梯度並將 PyTorch `heating VC` 壓低至 `0.08376`、Audit B 大幅改善至 `-10.25%`。
2. **`_optimize_simplex_blend` `NaN` 遮罩修正**：`y_va` 與 `y_vc` 各含 `461` 與 `217` 筆缺失目標值，未先遮罩 `np.isfinite` 造成 `np.abs(y - pred).mean()` 恆為 `NaN` 而誤觸全回退 `[1,0,0,0]`；修正後於迴圈前預先擷取有效索引 `ok_va` / `ok_vc`，並為存在 `p25_champion_oof` 未分離 `VA_SM` 基準之情境保留獨立 `tol_sm`。
3. **`fan_energy` 同基準 `S3 + 50% Rollout` 修正（避免 `_fan_post` 重複作用於 `p3_vasm`）**：
   - 嚴謹對比發現 P3 Champion 的 `rfan["win_vasm"]`（`2.66808`）係將已過雙峰閘門的 `rfan["p3_s3_sm"]`（`2.90548`）與未遮罩之 `rfl["d25_e70_va"][:, 3]` 各半混合而成；初版 `p4_ensemble.py` 在 `fan_energy` 觸發回退時仍重複套用 `_fan_post`，將 `2.66808` 異常推升至 `2.71861`（導致整體 `VA_SM` 暫時惡化 `+0.00833`）。
   - 將融合候選改回同基準之四家族 Stage 3 輸出 `[rfan["p3_s3_*"], cb_win, xgb_win, pt_gated]`，並於 `_fan_mix_roll50` 統一執行 `0.5 × ens_s3 + 0.5 × roll_f` ＋ `0.25m` 刻度四捨五入後，`VA / VA_SM / VC` 三視角隨即同步淨勝 P3。

---

## 4. 實驗結果：單家族基準 vs P4 跨家族 Ensemble

### 4.1 七組單家族模型 vs 最終 P4 Cross-Family Ensemble（全指標對照表）

| 模型家族 / 版本 | View A WMAE | `VA_SM` WMAE | View C WMAE | `indoor` (`VA / VASM / VC`) | `cool` (`VA / VASM / VC`) | `heat` (`VA / VASM / VC`) | `fan` (`VA / VASM / VC`) | Audit B Heat `30–50°F` | Audit B Fan `30–50°F` | Q4 `<2°F` (`in / heat / fan`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`lgbm_p3`（P3 基準 / LB `1.59451`）** | `1.31593` | `1.39942` | `1.63430` | `0.78504 / 0.80656 / 0.93696` | `0.43148 / 0.43148 / 2.76229` | **`2.08730 / 2.28441`** `/ 0.08422` | `2.49077 / 2.66808 / 3.45106` | `-21.31%` | `-4.48%` | `67.5036 / 9.5321 / 10.0739` |
| `catboost` | `1.38054` | `1.56577` | `1.67244` | `0.86352 / 1.06825 / 1.00280` | `0.43287 / 0.43287 / 2.80075` | `2.20558 / 2.34140 / 0.08292` | `2.53720 / 2.91809 / 3.47293` | `-20.55%` | **`+0.04%`** | `67.4818 / 8.4736 / 10.1718` |
| `catboost_kal30` | `1.35926` | `1.52592` | `1.65498` | `0.81032 / 0.96861 / 0.95915` | `0.43287 / 0.43287 / 2.80075` | `2.20558 / 2.34140 / 0.08292` | `2.53720 / 2.91809 / 3.47293` | `-20.55%` | `+0.04%` | `67.3792 / 8.4736 / 10.1718` |
| `xgboost` | `1.38460` | `1.68900` | `1.64710` | `0.85998 / 1.31648 / 0.96534` | **`0.42029 / 0.42029 / 2.71017`** | `2.28907 / 2.45708 /` **`0.08201`** | `2.49367 / 2.93469 / 3.51266` | `-22.34%` | `+3.92%` | `67.7781 / 7.5002 / 10.2348` |
| `xgboost_kal30` | `1.36083` | `1.59984` | `1.63356` | `0.80056 / 1.09357 /` **`0.93148`** | `0.42029 / 0.42029 / 2.71017` | `2.28907 / 2.45708 / 0.08201` | `2.49367 / 2.93469 / 3.51266` | `-22.34%` | `+3.92%` | `67.5722 / 7.5002 / 10.2348` |
| `pytorch_seq` | `1.43328` | `1.58865` | `1.71429` | `0.94852 / 1.09718 / 1.09686` | `0.42951 / 0.43459 / 2.81788` | `2.33725 / 2.42139 / 0.08376` | `2.50262 / 2.89292 / 3.47610` | **`-10.25%`** | **`-3.01%`** | `66.9855 / 10.4662 / 10.9909` |
| `pytorch_kal30` | `1.39934` | `1.54433` | `1.68960` | `0.86365 / 0.98637 / 1.03514` | `0.42951 / 0.43459 / 2.81788` | `2.33725 / 2.42139 / 0.08376` | `2.50262 / 2.89292 / 3.47610` | `-10.25%` | `-3.01%` | `67.1473 / 10.4662 / 10.9909` |
| **P4 Cross-Family Ensemble** | **`1.31169`**<br>(`-0.00424`) | **`1.39711`**<br>(`-0.00231`) | **`1.61824`**<br>(`-0.01606`) | **`0.78386`** `/ 0.80795 /` **`0.93293`** | **`0.41871 / 0.41984 / 2.69122`** | `2.08730 / 2.28441 / 0.08422` | **`2.48474 / 2.66541 / 3.44992`** | **`-21.31%`** | **`-4.48%`** | `67.4736 / 9.5321 / 10.2084` |

### 4.2 各目標最終選入策略與權重解析

1. **`indoor_temperature`（選用 `post_kal_(0.35, 0.35)`；`VA -0.00118`, `VA_SM +0.00139`, `VC -0.00403`）**：
   - 先將 Direct 層以 `0.80 × LGBM P2.5 Direct + 0.20 × PyTorch Raw` 融合，重過快取 Kalman v2（`λ_act = λ_flt = 0.35`）產生 `Kal_from_Dir`，再與 `lgbm_p3`（`w30@0.30`）取 **`0.50 × LGBM P3 + 0.50 × Kal(0.80 LGBM_Dir + 0.20 PyTorch_Raw)`**（`XGBoost Direct` 因 `VA_SM` 暴衝至 `1.31648` 遭 `tol_sm=0.002` 正確擋除）。
2. **`cooling_energy`（選用 `raw_tau45`；`VA -0.01277`, `VA_SM -0.01164`, `VC -0.07107`）**：
   - **最大單項突破**！完全替換出 LightGBM，由 **`0.75 × XGBoost + 0.25 × PyTorch Seq`** 搭配 `s1_p_cool_on >= 0.45` 閘門奪冠，僅靠冷氣即替整體 View C 貢獻 `-0.01421` WMAE 降幅，且同步改善 `VA` 與 `VA_SM`。
3. **`heating_energy`（保留 `LGBM P3 EB_K150_tau40` `[1.0, 0.0, 0.0, 0.0]`）**：
   - `CatBoost`（`VC 0.08292`, Audit B `-20.55%`）、`XGBoost`（`VC 0.08201`）與 `PyTorch`（`VC 0.08376`, Audit B `-10.25%`）於暖季與冷季對稱性皆展現價值，但受限於 `VA`（`2.205–2.337` vs LGBM `L1 + linear_tree Huber` `2.08730`）在嚴格 `tol=0.0002` 把關下未強行混入；`decoupled_EB` `K_EB ∈ {150, 200, 300}` 亦驗證 `EB_K150_tau40` 為最佳嚴格平衡點。
4. **`fan_energy`（選用 `s3_mix50_roll`；`VA -0.00603`, `VA_SM -0.00267`, `VC -0.00114`）**：
   - 在與 `p3_mix50_roll` 完全一致的 Stage 3 + 50% Rollout 結構下，單純形最佳化選出 **`0.25 × LGBM_S3 + 0.25 × XGBoost + 0.50 × PyTorch_Gated`**（再混 `0.50 × roll_f` 與 `0.25m` 刻度），使 **VA / `VA_SM` / VC 三視角同時擊敗 P3**，且 Audit B 穩定維持 `-4.48%`（`q1=5.9775, nonq1=5.7096`）。

### 4.3 Test Q4 跨家族分歧度（`q4_cross_std` — 評估 P5 啟動條件）

以 `[lgbm_p3, catboost_kal30, xgboost_kal30, pytorch_seq]` 四家族於 `test.csv`（`883,200` 筆）計算逐列標準差：

| 目標 | 整體中位數 (`median`) | 整體均值 (`all_mean`) | 啟動占比 (`mean_te > 0.05`) | **啟動時段中位數 (`active_med`)** | **啟動時段均值 (`active_mean`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `indoor_temperature` | `0.2387` | `0.3357` | `1.0000` | `0.2387` | `0.3357` |
| `cooling_energy` | `0.0000` | `0.0900` | `0.0681` | **`0.9516`** | **`1.3222`** |
| `heating_energy` | `0.0000` | `0.3522` | `0.2715` | **`1.0809`** | **`1.2974`** |
| `fan_energy` | `0.2165` | `0.4419` | `0.6663` | **`0.5116`** | **`0.6632`** |

- 顯見 P3 時期看似為 `0.0` 的 `cool/heat` 中位數只是因 >72% 時段設備關機；一旦進入實際啟動區間，四家族間存在高度正交分歧（`active_med ~ 0.95–1.08`, `active_mean ~ 1.30–1.32`），確實能為後續 **P5 跨家族 Pseudo-Labeling** 提供有效的信心加權依據。

---

## 5. 可重現執行指令、分散式節點配置與耗時

所有叢集節點皆透過 `.venv/bin/python` 執行，並顯式限制執行緒數（`OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`）：

1. **分散式訓練與各目標耗時**：
   - `ws1`（`OMP_NUM_THREADS=64, --n-jobs 64`）：`src/p4_gbdt_models.py --family xgboost --targets all --work-root /var/tmp/b13902103/ml_reg_p4_in --n-jobs 64` 完成 **`indoor_temperature`**（`1725.84s`）、**`cooling_energy`**（`468.15s`）、**`heating_energy`**（`1034.62s`）。
   - `ws3`（`OMP_NUM_THREADS=64, --n-jobs 64`）：`src/p4_gbdt_models.py --family xgboost --targets fan_energy`（`1088.18s`）接續 `--family catboost --targets cooling_energy`（`894.42s`）。
   - `ws8`（`OMP_NUM_THREADS=64, --n-jobs 64`）：`src/p4_gbdt_models.py --family catboost --targets all` 完成 **`indoor_temperature`**（`6002.34s`；sync 後即時終止重複之後續目標）。
   - `ws2`（`OMP_NUM_THREADS=64, --n-jobs 64`）：`src/p4_gbdt_models.py --family catboost --targets heating_energy --work-root .../scratch --n-jobs 64`（`5517.70s`）。
   - `ws9`（`OMP_NUM_THREADS=64, --n-jobs 64`）：`src/p4_gbdt_models.py --family catboost --targets fan_energy`（`3724.22s`）。
   - `ws10`（`OMP_NUM_THREADS=48, --n-jobs 48`）：`src/p4_pytorch_seq.py --work-root /var/tmp/b13902103/ml_reg_p4_in --epochs 10 --batch-size 128 --hidden 96 --stride 128 --lr 2.5e-3 --n-jobs 48`（`3767.15s`）。
2. **最終 Ensemble、Kalman v2 滾動與 CSV 匯出（`ws2`, `1117.43s` 含快取讀取）**：
   ```bash
   OMP_NUM_THREADS=32 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python src/p4_ensemble.py \
     --work-root /home/student/13/b13902103/.gemini/antigravity-cli/brain/c08e91b7-b568-46ff-8aeb-1ec22067acc8/scratch \
     --n-jobs 32
   ```
3. **驗證過之產出檔案**：
   - 提交檔（`37M`）：[submissions/p4_cross_family_ensemble_champion.csv](../../submissions/p4_cross_family_ensemble_champion.csv) — 共 `883,201` 行、`0` `NaN`、`id` 與 `sample_submission.csv` 完全一致；四目標統計 `indoor_temperature`: `min=57.634924, max=84.514817, mean=70.01676`；`cooling_energy`: `min=0.0, max=51.446790, mean=0.64269, frac0=0.9369`；`heating_energy`: `min=0.0, max=55.347534, mean=1.97335, frac0=0.7284`；`fan_energy`: `min=0.0, max=30.0, mean=5.37972, frac0=0.3741, tick_err=0.0`（**Kaggle Ref `59438313`, Public LB `1.58583`**，較 P3 `1.59451` 再降 **`-0.00868`**、累計較初始基線 `2.15367` 下降 **`-0.56784` / `-26.4%`**）。
   - Scratch OOF／中繼檔（`scratch/p4_work/`）：9 份各家族非 smoke OOF 與摘要 JSON、`kal_v2_boosters/`（24 個 `.txt`）、`p4_ensemble_oof.npz` 與 `p4_ensemble_summary.json`。

---

## 6. 限制與後續步驟

1. **Kaggle Public LB 已實測驗證突破 `1.59`**：Submission Ref **`59438313`** 實測 **Public LB `1.58583`**（較 P3 `1.59451` 再降 **`-0.00868`**；`2026-12-06` 當日剩餘 `1` 次提交額度）。
2. **`p25_champion_oof` 之 `VA_SM` 結構差異備忘**：上游 `p25_champion_oof.npz`（Direct 室溫）與 `rollout_float_cont_ep_reset.npz`（`50%` 閉環風扇）建立於 P3 `VA_SM` 開發前，於 `VA_SM` 比對時沿用 `VA` 列作為基準（本實驗已藉由為 `CatBoost / XGBoost / PyTorch` 全數補齊獨立真實 `VA_SM` 5-fold 並對 `fan_energy` 採同基準 S3 + 50% Rollout 修正比較偏差）。
3. **`heating_energy` 跨家族貢獻保留給 P5 評估**：`heating_energy` 因 `VA` 嚴格非退化門檻保留 `LGBM P3 EB_K150`，未來如測試 P5（以 **P4 Ensemble** 作為強教師產出含 `q4_cross_std` 權重之偽標籤），需遵循無 `household_id` 防護，僅將偽標籤餵給 `nohh` 對稱分支或純時序 PyTorch 模型驗證是否能同時改善 `heating` CV 與 Audit B。
