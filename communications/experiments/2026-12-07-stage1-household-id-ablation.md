# Stage 1 住戶 ID 消融：有 `household_id` vs 無 ID（誠實早停）

- 日期：2026-12-07
- 分支：`exp/hvac-dag-p2`
- 程式：[src/stage1_id_ablation.py](../../src/stage1_id_ablation.py)
- 結果：[results/stage1_id_ablation/](../../results/stage1_id_ablation/)（各變體 `VARIANT.json` 與執行 log）；OOF／test 預測 `VARIANT_oof.npz` 留在各節點 `/var/tmp/b13902103/s1_id/`（未入庫）

## 1. 目的

使用者原以為專案已全面移除住戶 ID。實際上，只有暖氣分支做了無 ID 版本：Stage 2 的 `s1_p_heat_nohh`、P3／P4 的 `make_symmetric_nohh_df`。Stage 1–P2.5 的主模型全都以 `household_id`（category）和 10 個住戶指紋欄作為特徵。先前的氣候區研究只是加入地區特徵（FE v3 `region_id/mds_*`）或以地區分層切 fold，從沒移除 ID。

本實驗在 Stage 1 直接模型上量測移除住戶 ID 的效果，評估指標有三項：
- View A（新住戶）
- View C（已知住戶的 9 月）
- test Q4 上 Q1 戶與非 Q1 戶的預測差距（Audit B）

## 2. 資料與特徵

- 資料：`data/raw/train.csv`、`data/raw/test.csv`。
- 特徵：`build_routed_exog_features`（`src/dag_p2_stage2.py`），即鎖定的 `routed_core_col08` Stage 1 分目標特徵：
  - 由 62 欄 `v2_nodoy` 底座加上物理群組組成。
  - indoor：`G_rc_deg+G_smart_rec+G_psychro`，共 87 欄。
  - cooling：`G_smart_rec+G_psychro`，共 77 欄。
  - heating：`G_rc_deg+G_smart_rec+G_balance`，共 86 欄。
  - fan：只用底座，共 62 欄。
  - 各欄的計算方式見 [Stage 1 HVAC 紀錄](2026-12-05-stage1-hvac-physics-and-priors-ablation.md)。
- 住戶指紋欄（`HH_FINGERPRINT_COLS`，`src/p3_kalman_symmetry_pseudo.py`）共 10 欄，以每戶全期統計量算出：
  - `hh_peak_utc_hour`
  - `hh_cool_sp_mean`、`hh_heat_sp_mean`
  - `hh_deadband_med`
  - `hh_cool_sp_std`、`hh_heat_sp_std`
  - `hh_outdoor_mean`
  - `cool_sp_rel_hh`、`heat_sp_rel_hh`、`outdoor_rel_hh`
- `climate_region`：`compute_climate_regions(test)` 的 8 區住戶對應表，轉為 category（1–8）。

| 變體 | 欄位變更 | 欄數 in/cool/heat/fan |
|---|---|---|
| `with_id` | 與 pipeline 相同 | 87/77/86/62 |
| `no_id` | 去掉 `household_id` | 86/76/85/61 |
| `no_id_region` | 去掉 `household_id`，加入 `climate_region` | 87/77/86/62 |
| `no_id_nofp_region` | 去掉 `household_id` 與 10 個指紋欄，加入 `climate_region`（同 P3 `make_symmetric_nohh_df`） | 77/67/76/52 |

## 3. 模型與驗證

- 每個目標分別以 `_eval_split_taes_flexible` 訓練一個 LightGBM，參數如下：
  - `objective=regression_l1`、`learning_rate=0.05`、`num_leaves=31`、`colsample_bytree=0.8`、`subsample=0.8`、`subsample_freq=1`、`force_col_wise=True`、`random_state=42`；其餘沿用 LightGBM 預設。
  - 樹數上限與早停 patience（`TAES_CFG`）：
    - indoor、heating、fan：2000 棵／50 輪。
    - cooling：固定 400 棵，不早停。
- 早停採 `ES_MODE=inner`：
  - View A：以下一折的驗證戶作為內層 holdout。
  - View C：以 8 月作為內層 holdout。
  - 選定樹數後以全部 fit 列重訓，評分 fold 不參與訓練。
- 驗證切分：
  - View A：`build_stratified_view_a_folds(use_targets=True)`，按氣候區分層、以住戶為單位分 5 折，只對 Q1 列評分。被評分的住戶在訓練中不存在，其 `household_id` 為未見類別。
  - View C：`build_splits()["sep_forward"]`，以 9 月之前訓練、9 月評分；住戶都在訓練中出現過。
- 評分：各目標的 pooled MAE；WMAE 權重 0.4/0.2/0.2/0.2。
- Test：取 View A 五折模型對 test 的平均預測（先截斷再平均）。Audit B 由 `compute_audit_b_test_gap` 計算，比較 test Q4 中 66 戶 Q1 戶與 134 戶非 Q1 戶的預測平均：
  - 整體。
  - 室外 30–50°F 溫帶（pct = nonq1/q1 − 1）。

## 4. 執行

各變體分別在一台節點上執行（2026-12-07 14:06 啟動，執行 13–18 分鐘）：

```bash
ES_MODE=inner OMP_NUM_THREADS=48 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python src/stage1_id_ablation.py --variant with_id --out-dir /var/tmp/b13902103/s1_id --n-jobs 48
```

`with_id`→ws8、`no_id`→ws9、`no_id_region`→ws10、`no_id_nofp_region`→ws6（`--n-jobs 36`）。

## 5. 結果

| 變體 | VA in | VA cool | VA heat | VA fan | **VA WMAE** | VC in | VC cool | VC heat | VC fan | **VC WMAE** |
|---|---|---|---|---|---|---|---|---|---|---|
| `with_id` | 0.90741 | 0.56691 | **2.38090** | **3.17973** | **1.58847** | **0.99657** | **3.11102** | **0.08704** | **3.64391** | **1.76702** |
| `no_id` | 0.93923 | 0.55408 | 2.46893 | 3.30236 | 1.64077 | 1.00827 | 3.17030 | 0.08734 | 3.89575 | 1.83399 |
| `no_id_region` | 0.93798 | 0.55206 | 2.47802 | 3.23266 | 1.62774 | 1.02661 | 3.15296 | 0.08729 | 3.93858 | 1.84641 |
| `no_id_nofp_region` | 1.10113 | **0.55049** | 2.47761 | 5.38459 | 2.12299 | 1.11396 | 3.31462 | 0.08744 | 4.78189 | 2.08237 |

Test 預測與 Audit B（30–50°F 溫帶，nonq1 相對 q1 的差距）：

| 變體 | test heating 平均 | heat q1 / nonq1（30–50°F） | heat gap | cool gap | fan gap | 整體 heat gap |
|---|---|---|---|---|---|---|
| `with_id` | 1.4229 | 3.198 / 1.778 | **−44.42%** | +81.34% | −14.54% | −35.19% |
| `no_id` | 1.9486 | 3.374 / 3.183 | −5.67% | +40.11% | −6.64% | −0.09% |
| `no_id_region` | 1.8919 | 3.245 / 3.069 | −5.40% | +42.34% | −9.01% | +1.01% |
| `no_id_nofp_region` | 2.0316 | 3.407 / 3.137 | −7.92% | +52.54% | −7.27% | +0.81% |

參考：`with_id` 的 View A 1.58847 比 `val` 早停時鎖定的 `routed_core_col08`（1.55729）差 +0.031，View C 1.76702 則比它的 1.77140 好；兩者都在先前紀錄的誠實早停偏差範圍內。cooling 不早停，因此 `with_id` 的 VA cooling 0.56691 與鎖定值完全相同，可作為重現檢查。

## 6. 解讀

1. **從整體分數看，住戶 ID 有用，而且連新住戶也受益。**
   - 去掉 ID 後，View A WMAE 變差 +0.039 到 +0.052，View C 變差 +0.067 到 +0.079。
   - View A 評的是訓練時沒見過的住戶。這些住戶沒有 ID 可用，卻仍然受益，推測原因是：訓練時 ID 吸收了各戶的固定差異，其他特徵因此學到較乾淨的天氣／設定溫度關係。這是推測，未驗證。
   - 只有 cooling 的 View A 在去掉 ID 後略好（−0.013 到 −0.016），但 View C 變差。
2. **住戶指紋欄比 ID 本身重要得多**，尤其對 fan 與 indoor：
   - 連同指紋一起去掉時，fan 的 View A 從 3.18 變為 5.38，indoor 從 0.91 變為 1.10。
   - 這和 fan 設備分析的結論一致：各戶的鼓風機控制模式差很多。
   - `climate_region` 無法取代 ID：`no_id_region` 對 `no_id` 只在 VA fan 與 VA WMAE 稍好，VC 反而更差。
3. **heating 的 Q1／非 Q1 偏差幾乎全部來自住戶 ID**：
   - 有 ID 時，30–50°F 溫帶非 Q1 戶的預測低了 44%。
   - 去掉 ID 後，差距只剩 −5% 到 −8%，整體差距約 0%，test heating 平均提高 37%（1.42→1.95）。
   - 這說明 ID 會把非 Q1 戶「夏天不開暖氣」的歷史帶到冬天，正是 Stage 2／P3 設計無 ID 暖氣分支的理由。
   - 但 View A heating 反而變差（2.381→2.469），而 View A 只評有 Q1 的 66 戶，所以 CV 看不到非 Q1 戶的情況。
4. 結論：主模型不應整體移除 ID 或指紋欄。heating 維持現行做法，即帶 ID 主模型加上無 ID 分支，依暖氣曝光量混合（EB）。值得探討的方向是：
   - 讓無 ID 分支在非 Q1 戶上的權重更高。
   - cooling 在 30–50°F 有 +40% 到 +81% 的同型偏差（非 Q1 戶較高），應另行檢查。

## 7. 限制

- 只量測 Stage 1 直接模型，沒有往下游 Stage 2–P3 傳遞，所以這些數字不等於最終 pipeline 的效果。
- View A 只評 Q1 戶，無法直接衡量 heating 對非 Q1 戶的外推；Audit B 只比較兩群的預測平均，沒有真值。
- 每個變體只跑一個種子（42）；`climate_region` 只測了 8 區類別，沒有測 `mds_*` 連續座標。
- 沒有提交 Kaggle。
