# 特徵工程 v3（氣象補缺、去偏住戶畫像、氣候空間、`dayofyear` 消融）與正則化多機 TAES 實驗

- **日期**：2026-12-05
- **狀態**：完成
- **程式**：
  - [src/cv_stratified.py](../../src/cv_stratified.py)（`compute_weather_similarity`、`compute_climate_space`、`impute_outdoor_weather`）
  - [src/fe_v3_experiment.py](../../src/fe_v3_experiment.py)（FE v3 特徵倉建置、未正則化消融與正則化多機 TAES 提交）
- **產出提交檔**（均通過 `883,200` 筆、`sample_submission.csv` ID 對齊、有限值與非負檢查）：
  - `submissions/lightgbm_v2_nodoy_reg_region_load_5fold_taes.csv`（`71,041,983 bytes`）— View A `1.57458`，去 `dayofyear`（**Kaggle LB `1.84887` 現行最佳**）
  - `submissions/lightgbm_v3_q4_doy_reg_region_load_5fold_taes.csv`（`70,855,233 bytes`）— **View A 最佳 (`1.56116`)**，含 `dayofyear`（Kaggle LB `1.90012`）
  - `submissions/lightgbm_v3_clim_q4_nodoy_reg_region_load_5fold_taes.csv`（`71,814,346 bytes`）— 完整 FE v3 去 `dayofyear` (`1.57596`，Kaggle LB `1.84985`)
  - `submissions/lightgbm_v2_base_reg_region_load_5fold_taes.csv`（`70,811,936 bytes`）— View C 次佳 (`1.75809`)
  - `submissions/lightgbm_v3_clim_q4_doy_reg_region_load_5fold_taes.csv`（`71,076,626 bytes`）— **View C 最佳 (`1.75589`)**，View A `1.59053`
  - `submissions/lightgbm_v3_q4_nodoy_reg_region_load_5fold_taes.csv`（`71,853,391 bytes`）
  - `submissions/lightgbm_v2_nodoy_unreg_region_load_5fold_taes.csv`（`70,474,550 bytes`）

---

## 1. 目的

在鎖定的 **`region_load_viewA`**（主指標）＋ **View C (`sep_forward`)** 雙視角上，系統化檢驗 P0 後半段的四項假設：
1. **鄰居室外氣象補缺**：修補 `train` 與 `test` 偶發 `Outdoor_Temperature` / `Outdoor_Humidity` 缺值，避免滾動特徵斷裂。
2. **去偏 Q4 共同窗口住戶畫像 (`q4_hh_prof`) 與拔除 `household_profile`**：消除原 `all_v2` `Group 3` 因訓練集階梯式加入造成的夏季偏高偏差（例如 4–6 月加入戶之 `hh_outdoor_mean` 較其 Q4 均溫高出 `10.9–12.8°F`，而 9 月加入戶僅高 `2.4°F`）。
3. **氣候空間特徵 (`region_id`, `mds_1`, `mds_2`)**：導入 8 個氣候區類別與正負號標準化之 2D Classical MDS 座標。
4. **移除單調 `dayofyear` (`--no-doy`) 與 LightGBM 行列取樣正則化 (`colsample_bytree=0.8, subsample=0.8, subsample_freq=1`)**：診斷第一輪補缺退步根因後，透過 `ws1`–`ws6` 六機平行對照四因素的單獨與組合效應。

---

## 2. 資料來源、前處理與新特徵定義

- **資料來源**：`data/raw/train.csv`（`1,315,200` 筆，200 戶）與 `data/raw/test.csv`（`883,200` 筆，200 戶）。
- **鄰居室外氣象補缺 (`impute_outdoor_weather`)**：
  - 使用 Test Q4（`4,416` 步）200×200 `Outdoor_Temperature` Pearson 相關係數 `corr_t` 與平均絕對溫差 `mae_t` 矩陣。
  - 對任一缺失 `Outdoor_Temperature` 或 `Outdoor_Humidity` 的 `(timestamp, household_id)`，篩選同時刻有觀測且 `corr_t >= 0.98` 的鄰居，取 `mae_t` 最小的前 `Top-3` 戶以反距離權重 `w = 1 / max(mae_t, 0.05)` 加權填補（先於合併時序計算任何 lag/rolling/lead 之前執行）。
  - **實際修補統計**：
    - `train.csv`：`Outdoor_Temperature` 與 `Outdoor_Humidity` 各由 `1,057` 筆缺失修補 **`720` 筆**（`68.1%`），剩 `337` 筆；
    - `test.csv`：`Outdoor_Temperature` 與 `Outdoor_Humidity` 各由 `720` 筆缺失修補 **`672` 筆**（`93.3%`），剩 `48` 筆。
- **基礎 `all_v2` 特徵（63 維）**：完全沿用 `src/fe_v2_experiment.py` 的 `build_v2_features`（數值型轉 `float32`，非目標 `category` 欄位保留 `household_id` 與 `Schedule`）。
- **氣候空間特徵（3 維，`compute_climate_space`）**：
  - `region_id`：對 `mae_t` 做 Ward 階層分群切為 8 群（由冷到暖 `1..8`，戶數 `R1:2, R2:50, R3:19, R4:11, R5:35, R6:21, R7:27, R8:35`），設為 `category` 型別。
  - `mds_1`, `mds_2`（`float32`）：對 `mae_t^2` 雙中心化做 Classical MDS 取前兩特徵向量，並強制與 Test Q4 均溫（`corr > 0.99`）及室外溫一次諧波日峰 UTC 小時同向固定正負號。
- **去偏 Q4 共同窗口住戶畫像（9 維，`_build_q4_hh_profile`）**：
  - 僅使用全體 200 戶完整重疊的 Test Q4 切片（`4,416` 步）計算每戶統計：`hh_q4_cool_sp_mean`、`hh_q4_heat_sp_mean`、`hh_q4_deadband_med`、`hh_q4_cool_sp_std`、`hh_q4_heat_sp_std`、`hh_q4_outdoor_mean`，再於全長計算相對偏移 `cool_sp_rel_hh_q4`、`heat_sp_rel_hh_q4`、`outdoor_rel_hh_q4`（皆為 `float32`），替換原 `all_v2` 的 `Group 3 (household_profile)`。

---

## 3. 模型、超參數、驗證切分與執行環境

- **驗證切分與評分**：
  - **View A（主指標）**：`region_load_viewA`（[src/cv_stratified.py](../../src/cv_stratified.py)，66 戶 Q1 依 8 氣候區＋Q1 列數＋暖氣/風扇總量分層 5-Fold），統計 Pooled OOF MAE（0.4 室溫 / 0.2 冷 / 0.2 暖 / 0.2 風扇）與 5 折母體標準差 `std(ddof=0)`。
  - **View C（前向對照）**：`sep_forward`（1–8 月訓練 → 9 月驗證）。
- **模型與超參數**：各目標獨立 `lightgbm.LGBMRegressor`，`objective='regression_l1'`、`learning_rate=0.05`、`num_leaves=31`、`force_col_wise=True`、`random_state=42`、`verbosity=-1`（未設定參數沿用 LightGBM `4.6.0` 預設；耗能預測截斷至 `>= 0`）。
  - 未正則化基準：`colsample_bytree=1.0, subsample=1.0, subsample_freq=0`
  - 正則化設定：`colsample_bytree=0.8, subsample=0.8, subsample_freq=1`
  - TAES：`indoor_temperature` / `heating_energy` / `fan_energy` 為 `(max_iter=2000, early_stopping=50)`；`cooling_energy` 固定 `400` 棵樹。
- **多機與資源安全上限檢查**：
  - 各工作站（`ws1`–`ws6`）皆為 Dual Intel Xeon Platinum 8352V（144 logical CPUs、755 GiB RAM），`/etc/security/limits.d/wslab.conf` 限制 **`@student` `nproc = 2048` threads**、`open files = 1024`。
  - 先前單機序列消融（`ws2`）設 `OMP_NUM_THREADS=36 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 --n-jobs 36`；六機平行 TAES 掃描於 `ws1`–`ws6` 每機各跑 1 個進程並設 `OMP_NUM_THREADS=72 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 --n-jobs 72`（每機遠低於 `2048` 執行緒上限）。
  - Python：`.venv/bin/python`（Python `3.12.16`、LightGBM `4.6.0`、pandas `2.2.3`、NumPy `2.1.3`、SciPy `1.18.1`、scikit-learn `1.6.0`）。

---

## 4. 實驗一：未正則化固定 300 樹消融與根因診斷

### 4.1 Round 1 單因子消融（`col1.0 / sub1.0`，耗時 `1317.06s` / `22m23s`）

指令：
```bash
OMP_NUM_THREADS=36 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python src/fe_v3_experiment.py \
  --mode ablate --n-jobs 36 --out-json .../fe_v3_ablate.json
```

| 變體 | 特徵數 | View A WMAE | Δ View A | 室溫 | 冷氣 | 暖氣 | 風扇 | Fold Std | View C WMAE | Δ View C |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v2_base` (`impute=False`) | 63 | **1.61618** | 0.00000 | 0.98368 | 0.56869 | 2.35826 | **3.18658** | 0.15209 | **1.83767** | 0.00000 |
| `v2_imp` (`impute=True`) | 63 | 1.64793 | +0.03175 | 0.97826 | 0.56597 | 2.38577 | 3.33140 | **0.13975** | 1.84014 | +0.00247 |
| `v2_imp_climate` | 66 | 1.64148 | +0.02530 | 0.97737 | 0.56678 | 2.35333 | 3.33254 | 0.14749 | 1.84654 | +0.00887 |
| `v2_imp_no_hhprof` | 54 | 1.63630 | +0.02012 | 1.00130 | 0.57328 | 2.35894 | 3.24671 | 0.14799 | 1.84354 | +0.00587 |
| `v2_imp_q4_hhprof` | 63 | 1.62875 | +0.01257 | 0.97867 | 0.56735 | **2.35264** | 3.26644 | 0.14342 | 1.84281 | +0.00514 |
| `v2_imp_no_doy` | 62 | 1.62219 | +0.00601 | **0.96987** | **0.56085** | 2.38444 | 3.22593 | 0.14563 | 1.86667 | +0.02900 |

### 4.2 `v2_imp` 退步根因診斷（Fold 2 `fan_energy`）

`v2_imp` 僅修補訓練集 `720 / 1,315,200`（`0.055%`）筆缺值，且檢查各折發現 **Fold 2 驗證戶的 Q1 與完整訓練期皆有 `0` 筆氣象缺值**，但 Fold 2 風扇 MAE 卻從 `3.37116` 暴跳至 `3.83077`（`+0.45961`）。追蹤差異發現補缺同時微調了 9 戶（`92,544` 列）的 `hh_outdoor_mean`／`outdoor_rel_hh`，使無取樣正則化的預設 L1 LightGBM 產生分裂路徑劇烈漂移：

| Fold 2 `fan_energy` (300 樹) | `default (col1.0/sub1.0, seed=42)` | `colsample=0.8, subsample=0.8, subsample_freq=1`（3 seeds: `[42, 100, 2026]`） | 3-seed 平均 |
| --- | ---: | --- | ---: |
| `v2_base (raw)` | 3.37116 | `[2.98318, 2.95834, 2.94714]` | 2.96289 |
| `v2_imp (imputed)` | 3.83077 | `[3.07810, 3.01613, 2.88952]` | 2.99458 |
| `v2_raw_q4_hhprof` | 3.54993 | `[2.94619, 2.91322, 2.99635]` | **2.95192** |
| `v2_imp_q4_hhprof` | 3.62335 | `[2.94775, 2.97749, 2.96102]` | 2.96209 |

加入 `colsample_bytree=0.8, subsample=0.8, subsample_freq=1` 後，Fold 2 風扇 MAE 直接下降 `-0.41`～`-0.87`，同時徹底消除 `v2_imp` 與 `q4_hhprof` 的分裂抖動。

---

## 5. 實驗二：`ws1`–`ws6` 六機平行 7 模型 TAES 對照

將 `.venv`、uv Python runtime、`src/` 與 `data/raw/` 同步至 `ws1, ws3, ws4, ws5, ws6` 後，於 6 台工作站各以 `72` threads 同步執行 `--mode submit`（總牆鐘時間僅 **`9m1s`**）：

### 5.1 `region_load_viewA` ＋ View C 完整 TAES 表現

| 模型名稱（工作站） | 特徵數 | 設定 (`imp / clim / hhprof / doy / reg`) | View A WMAE | 室溫 (0.4) | 冷氣 (0.2) | 暖氣 (0.2) | 風扇 (0.2) | Fold Std | View C WMAE | 耗時 (s) |
| --- | :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *基準：`all_v2_unreg`（LB `1.91667`）* | 63 | `F / F / comb / T / col1.0` | 1.57775 | 0.90221 | 0.56797 | **2.33941** | 3.17695 | 0.17166 | 1.81426* | 375.13 |
| `v2_base_reg`（`ws1`） | 63 | `F / F / comb / T / col0.8,sub0.8` | 1.58325 | 0.89675 | 0.57162 | 2.38061 | 3.17051 | 0.16000 | **1.75809** | 492.17 |
| `v2_nodoy_unreg`（`ws2`） | 62 | `F / F / comb / F / col1.0` | 1.59925 | 0.90277 | 0.57118 | 2.35262 | 3.26691 | 0.17438 | 1.83522 | 449.98 |
| `v2_nodoy_reg`（`ws3`） | 62 | `F / F / comb / F / col0.8,sub0.8` | 1.57458 | 0.90616 | 0.57124 | 2.39086 | **3.09851** | 0.15357 | 1.77832 | 489.33 |
| **`v3_q4_doy_reg`（`ws4`）** | 63 | `T / F / q4 / T / col0.8,sub0.8` | **1.56116** | **0.89002** | **0.56061** | 2.35984 | 3.10529 | 0.15327 | 1.76837 | 501.78 |
| `v3_clim_q4_doy_reg`（`ws2` 補跑） | 66 | `T / T / q4 / T / col0.8,sub0.8` | 1.59053 | 0.91623 | 0.57062 | 2.35400 | 3.19555 | 0.16457 | **1.75589** | 431.81 |
| `v3_q4_nodoy_reg`（`ws5`） | 62 | `T / F / q4 / F / col0.8,sub0.8` | 1.58741 | 0.89443 | 0.57695 | 2.40331 | 3.16792 | 0.15435 | 1.79426 | 468.55 |
| `v3_clim_q4_nodoy_reg`（`ws6`） | 65 | `T / T / q4 / F / col0.8,sub0.8` | 1.57596 | 0.91339 | 0.56462 | 2.37558 | 3.11280 | **0.14998** | 1.78607 | 477.29 |

*\*註：`all_v2_unreg` 之 View C TAES `1.81426` 引自 [2026-12-04-fe-v2-and-target-aware-es.md](2026-12-04-fe-v2-and-target-aware-es.md)（View C 與 View A 切法無關）。*

### 5.2 View A 各折 `best_iteration_`、View C 分項與 Test Q4 預測比較

| 模型名稱 | View A `indoor` 樹數 (`mean`) | View A `heat` 樹數 (`mean`) | View A `fan` 樹數 (`mean`) | View C (`in / cl / ht / fn`) | Test Q4 均值 (`in / cl / ht / fn`) | 對 LB `1.91667` 逐列 MAD (`in / cl / ht / fn`) |
| --- | --- | --- | --- | --- | --- | --- |
| `all_v2_unreg` | `1074.2` (`436–1839`) | `287.8` (`134–596`) | `198.6` (`152–256`) | `0.953 / 3.102 / 0.086 / 3.977` | `70.333 / 0.892 / 1.211 / 4.933` | `0 / 0 / 0 / 0` |
| `v2_base_reg` | `1083.4` (`579–1997`) | `327.8` (`172–506`) | `219.4` (`129–319`) | `0.959 / 3.162 / 0.087 / 3.625` | `70.347 / 0.860 / 1.367 / 4.927` | `0.196 / 0.131 / 0.262 / 0.427` |
| `v2_nodoy_unreg` | `939.6` (`524–1397`) | `436.4` (`59–849`) | `154.0` (`110–211`) | `0.994 / 3.137 / 0.087 / 3.965` | `69.995 / 0.880 / 1.233 / 4.879` | `0.493 / 0.066 / 0.136 / 0.328` |
| `v2_nodoy_reg` | `858.2` (`686–1065`) | `343.8` (`71–711`) | `461.2` (`115–1066`) | `1.002 / 3.132 / 0.088 / 3.668` | `70.018 / 0.852 / 1.402 / 4.946` | `0.521 / 0.125 / 0.297 / 0.601` |
| **`v3_q4_doy_reg`** | `1000.6` (`581–1354`) | `357.0` (`99–679`) | `479.4` (`115–978`) | `0.962 / 3.157 / 0.087 / 3.674` | `70.333 / 0.865 / 1.394 / 4.989` | `0.212 / 0.134 / 0.289 / 0.526` |
| `v3_clim_q4_doy_reg` | `852.0` (`349–1216`) | `355.8` (`94–654`) | `213.2` (`100–426`) | `0.961 / 3.137 / 0.087 / 3.632` | `70.341 / 0.876 / 1.346 / 4.873` | `0.221 / 0.120 / 0.247 / 0.469` |
| `v3_q4_nodoy_reg` | `985.8` (`717–1418`) | `408.2` (`131–699`) | `321.2` (`119–1062`) | `1.002 / 3.154 / 0.087 / 3.726` | `70.000 / 0.849 / 1.454 / 4.885` | `0.522 / 0.128 / 0.335 / 0.585` |
| `v3_clim_q4_nodoy_reg` | `853.4` (`508–1276`) | `445.8` (`95–716`) | `414.6` (`72–1019`) | `1.002 / 3.126 / 0.087 / 3.714` | `70.030 / 0.846 / 1.443 / 4.841` | `0.515 / 0.123 / 0.318 / 0.603` |

---

## 6. 結論、限制與下一步建議

1. **`colsample_bytree=0.8, subsample=0.8, subsample_freq=1` 效果顯著**：
   - 使 View C（9 月）整體 MAE 由 `1.81426` 大幅壓低至 **`1.75809`**（`-0.05617`，主因 `fan_energy` 由 `3.977` 降至 `3.625`），View A 五折標準差亦普遍縮小（`0.172 -> 0.150–0.160`），且讓 Test Q4 暖氣預測均值由 `1.211` 提升至 `1.367–1.454`。
2. **`v3_q4_doy_reg` 為本輪 View A 最優（`1.56116` vs `1.57775`）且 Kaggle 實測創下新高 `1.90012`**：
   - 以無階梯加入偏差的 Q4 共同窗口 `hh_prof` 搭配氣象補缺與正則化，在 View A 四目標創下室溫 **`0.89002`**、冷氣 **`0.56061`**、風扇 `3.10529`、總加權 **`1.56116`**（較 `all_v2` `1.57775` 降 **`-0.01659`**），View C 達 `1.76837`（較舊版 `1.81426` 降 `-0.04589`）。
   - **Kaggle Leaderboard 實測結果**：`submissions/lightgbm_v3_q4_doy_reg_region_load_5fold_taes.csv`（Submission ref `59378378`）實測 Public Score = **`1.90012`**（相較前一版 `all_v2` `region_load` 之 `1.91667` 再降 **`-0.01655`**，與本地 View A `-0.01659` 降幅幾乎一比一吻合）。
3. **移除 `dayofyear` 在 Kaggle Test Q4 獲得決定性驗證（LB 暴降 `-0.05125` 至 `1.84887`）**：
   - **Kaggle Leaderboard 實測結果**：`submissions/lightgbm_v2_nodoy_reg_region_load_5fold_taes.csv`（Submission ref `59378428`）實測 Public Score = **`1.84887`**，相較帶 `dayofyear` 的 `v3_q4_doy_reg`（`1.90012`）大幅再降 **`-0.05125`**、較 `all_v2` `region_load`（`1.91667`）累計降 **`-0.06780`**！
   - **原因解析**：儘管保留 `dayofyear` 在 1–9 月驗證集（View A `1.56116`、View C `1.76837`）看起來更準，但因為訓練期最大 `dayofyear = 273`（9 月 30 日），進入 10–12 月測試期（`274–365`）後單調 `dayofyear` 全部卡在 9 月底邊界葉節點，導致室溫均值偏高約 `+0.33°F`（`70.33 vs 70.02°F`）而嚴重低估深秋／冬季降溫。改由可平滑外推的 `doy_cos` 與長熱慣性接手後，Test Q4 泛化立刻獲得巨大改善，**後續所有模型應全面移除單調 `dayofyear`（`--no-doy`）**。
   - 在去 `dayofyear` 設定下加入氣候空間特徵（`v3_clim_q4_nodoy_reg` vs `v3_q4_nodoy_reg`），可同時改善 View A（`1.58741 -> 1.57596`，`-0.01145`，折間標準差降至全場最低 `0.14998`）與 View C（`1.79426 -> 1.78607`）。實測 Kaggle Public Score（Submission ref `59381650`）為 **`1.84985`**，與本地 View A 排序高度吻合（`v2_nodoy_reg` CV `1.57458` / LB **`1.84887`** vs `v3_clim_q4_nodoy_reg` CV `1.57596` / LB **`1.84985`**，兩者差距僅 `+0.00098`），且較所有含 `dayofyear` 模型（`1.90012`）大勝約 `0.050`。
   - 反之在保留 `dayofyear` 與 `q4_hh_prof` 的情況下再疊加氣候空間（`v3_clim_q4_doy_reg`，66 特徵），View C 雖進一步降至全場最低 **`1.75589`**（略勝 `v2_base_reg` 之 `1.75809`），但 View A 卻從 `1.56116` 回升至 **`1.59053`**（`indoor` `0.89002 -> 0.91623`、`fan` `3.10529 -> 3.19555`；與 `v3_q4_doy_reg` 逐列 MAD：`indoor=0.13957, cool=0.09047, heat=0.17418, fan=0.42181`）。主因是 `v3_q4_doy_reg` 已含 `hh_q4_outdoor_mean`（與 `mds_1` 相關 `> 0.99`）、`hh_peak_utc_hour` 與 `household_id`，在 `colsample_bytree=0.8` 下重複加入住戶氣候代理變數會稀釋跨戶泛化分裂品質。
4. **限制與後續方向**：
   - 本輪尚未執行未正則化直接對照 `q4_hhprof`；綜合 View A、View C 與 Kaggle LB 實測結果，後續進入 **P1（Two-Stage OOF 目標物理耦合串接）** 與 **P2（極端低溫外推）** 應以 **`v2_nodoy_reg`（62 特徵，`--no-doy` ＋ `col0.8/sub0.8`，CV `1.57458` / LB `1.84887`）** 為統一鎖定底座，並將 `v3_clim_q4_nodoy_reg`（`1.84985`）留作 P3 多樣性融合候選。
