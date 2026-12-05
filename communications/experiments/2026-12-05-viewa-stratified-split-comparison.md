# View A 分層切分對照實驗（相同 `all_v2` 特徵）

- **日期**：2026-12-05
- **狀態**：完成
- **程式**：
  - [src/cv_stratified.py](../../src/cv_stratified.py)（8 氣候區分群與確定性分層 Group 5-Fold）
  - [src/compare_viewa_splits.py](../../src/compare_viewa_splits.py)（固定特徵控制變因對照與提交檔產出）
- **產出提交檔**（未覆寫原 LB `1.93369` 檔案 `submissions/lightgbm_all_v2_viewA_5fold_taes.csv`）：
  - `submissions/lightgbm_all_v2_region_only_5fold_taes.csv`（`883,200` 筆，通過唯一 ID / 有限值 / 非負檢查）
  - `submissions/lightgbm_all_v2_region_load_5fold_taes.csv`（`883,200` 筆，通過唯一 ID / 有限值 / 非負檢查）

---

## 1. 目的

在**完全鎖定 `all_v2`（63 個純外生特徵）與相同 LightGBM 超參數**的控制變因條件下，檢驗把原 View A（Q1 跨戶 OOD 5-Fold）改為「氣候區均勻分層」後，對以下四件事的實際影響：
1. 5 折之間氣候區分布、樣本數與暖氣/風扇強度是否更均衡。
2. 固定 300 棵樹下的 Pooled OOF Weighted MAE 與各折波動（標準差與極差）。
3. Target-Aware Early Stopping（TAES）下各折最佳樹數（`best_iteration_`）的穩定性，是否消除原先 Fold 0 `heating_energy` 僅 `31` 棵樹崩潰的問題。
4. Test Q4 預測分布與既有最佳提交檔 `lightgbm_all_v2_viewA_5fold_taes.csv`（LB `1.93369`）之差異。

---

## 2. 資料來源、特徵與前處理

- **資料來源**：`data/raw/train.csv`（`1,315,200` 筆，200 戶；Q1 `< 2017-04-01` 共 `66` 戶、`144,384` 筆）與 `data/raw/test.csv`（`883,200` 筆，200 戶）。
- **前處理與特徵（完全沿用，無任何修改）**：透過 [src/fe_v2_experiment.py](../../src/fe_v2_experiment.py) 的 `build_v2_features(combined)` 建置 `all_v2` 變體（共 `63` 維特徵，包含 `hvac_all` 18 維 + `inertia_season` 22 維 + `setpoint_dynamics` 14 維 + `household_profile` 9 維；非類別特徵為 `float32`，所有 lag/rolling/lead 皆依連續 30 分鐘 `segment` 隔離，未使用任何目標值）。特徵建置耗時 `9.1s`。

---

## 3. 三種 View A 5-Fold 驗證切分方式

首先透過 `compute_climate_regions(test)` 對 200 戶在 Test Q4（`4,416` 步）的 `Outdoor_Temperature` 兩兩 MAE 矩陣執行 Ward 階層分群（`scipy.cluster.hierarchy`），依各群 Q4 均溫由冷至暖編號 `R1`–`R8`（戶數：`R1:2, R2:50, R3:19, R4:11, R5:35, R6:21, R7:27, R8:35`）。接著對 Q1 的 `66` 戶比較三種住戶級（Group OOD）切分：

1. **`old_viewA`**（基準，`src/cv_eval.py`）：將 66 戶依 `(q1_rows, household_id)` 排序後以 `index % 5` 輪詢分配。
2. **`region_only_viewA`**（純外生、零目標資訊）：
   - 先依 `["region", q1_rows / target_rows, "household_id"]` 排序並以蛇形（`0,1,2,3,4,4,3,2,1,0,...`）初始化，保證每區各折戶數差 `<= 1` 且每折總戶數為 `13` 或 `14`。
   - 再執行確定性同氣候區成對交換（within-region pairwise swap），最小化各折 `q1_rows` 相對平方偏差。
3. **`region_load_viewA`**（氣候區 ＋ 列數 ＋ Q1 暖氣/風扇強度分層）：
   - 排序鍵改為 `q1_rows/target_rows + heat_sum/target_heat + fan_sum/target_fan`，同樣蛇形初始化並執行同區成對交換，同時最小化 `q1_rows`、`heating_energy` 總量與 `fan_energy` 總量之各折相對平方偏差（不改變各折與各區戶數限制，且訓練過程仍完全隔離驗證戶之 Q1 資料）。

### 各切分每折 Q1 列數、均溫、目標均值與氣候區分布

| 切分方式 | Fold | 戶數 | Q1 列數 | Q1 室外均溫 | 暖氣均值 | 風扇均值 | 冷氣均值 | R1 | R2 | R3 | R4 | R5 | R6 | R7 | R8 |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `old_viewA` | 0 | 14 | 30,576 | 51.79 | 1.59 | 2.86 | 0.55 | 0 | 2 | 0 | 2 | 5 | 2 | 2 | 1 |
| `old_viewA` | 1 | 13 | 27,216 | 55.22 | 3.03 | 8.89 | 0.64 | 1 | 2 | 0 | 0 | 3 | 3 | 1 | 3 |
| `old_viewA` | 2 | 13 | 28,032 | 46.42 | 5.52 | 7.97 | 0.24 | 0 | 5 | 3 | 0 | 0 | 0 | 0 | 5 |
| `old_viewA` | 3 | 13 | 28,848 | 52.52 | 2.44 | 4.14 | 0.90 | 1 | 3 | 0 | 1 | 2 | 1 | 5 | 0 |
| `old_viewA` | 4 | 13 | 29,712 | 49.47 | 3.85 | 11.48 | 0.81 | 0 | 1 | 3 | 1 | 3 | 1 | 2 | 2 |
| `region_only_viewA` | 0 | 13 | 28,800 | 53.73 | 2.11 | 8.24 | 0.76 | 1 | 2 | 2 | 0 | 2 | 2 | 2 | 2 |
| `region_only_viewA` | 1 | 13 | 28,800 | 51.04 | 3.12 | 4.62 | 1.02 | 1 | 2 | 1 | 1 | 2 | 2 | 2 | 2 |
| `region_only_viewA` | 2 | 13 | 28,896 | 49.49 | 2.40 | 8.72 | 0.81 | 0 | 3 | 1 | 1 | 3 | 1 | 2 | 2 |
| `region_only_viewA` | 3 | 13 | 28,944 | 49.53 | 3.38 | 5.49 | 0.26 | 0 | 3 | 1 | 1 | 3 | 1 | 2 | 2 |
| `region_only_viewA` | 4 | 14 | 28,944 | 51.56 | 5.26 | 8.04 | 0.30 | 0 | 3 | 1 | 1 | 3 | 1 | 2 | 3 |
| `region_load_viewA` | 0 | 13 | 30,000 | 52.28 | 2.93 | 6.81 | 0.68 | 1 | 2 | 2 | 0 | 2 | 2 | 2 | 2 |
| `region_load_viewA` | 1 | 13 | 29,040 | 52.08 | 3.22 | 7.00 | 0.65 | 1 | 2 | 1 | 1 | 2 | 2 | 2 | 2 |
| `region_load_viewA` | 2 | 13 | 29,616 | 49.27 | 3.04 | 6.63 | 0.51 | 0 | 3 | 1 | 1 | 3 | 1 | 2 | 2 |
| `region_load_viewA` | 3 | 13 | 28,752 | 49.23 | 3.30 | 7.17 | 0.48 | 0 | 3 | 1 | 1 | 3 | 1 | 2 | 2 |
| `region_load_viewA` | 4 | 14 | 26,976 | 52.56 | 3.86 | 7.54 | 0.84 | 0 | 3 | 1 | 1 | 3 | 1 | 2 | 3 |

---

## 4. 模型、超參數、評分與執行環境

- **模型與超參數**：透過 `fit_predict_target_aware` 呼叫各目標獨立 `lightgbm.LGBMRegressor`，`objective='regression_l1'`、`learning_rate=0.05`、`num_leaves=31`、`force_col_wise=True`、`random_state=42`、`n_jobs=64`、`verbosity=-1`，其餘未設定參數沿用 LightGBM `4.6.0` 預設；耗能預測截斷至 `>= 0`。
- **兩組訓練策略**：
  - `fixed_300`：四目標皆固定 `n_estimators=300`（無 Early Stopping）。
  - `taes`（Target-Aware ES）：`indoor_temperature`、`heating_energy`、`fan_energy` 為 `(max_iter=2000, early_stopping_rounds=50)`；`cooling_energy` 固定 `400` 棵樹，不經 Q1 驗證集提早停止。
- **評分方式**：Pooled OOF Weighted MAE（將 5 折全部 `144,384` 筆 Q1 驗證預測合併後以 `0.4 * indoor + 0.2 * cool + 0.2 * heat + 0.2 * fan` 計算），並額外統計 5 折各自 Weighted MAE 的平均、母體標準差（`std(ddof=0)`）與極差（`max - min`）。
- **環境與執行指令**：
  - 硬體／OS：Linux、Dual Intel Xeon Platinum 8352V（144 logical CPUs）、755 GiB RAM（`OMP_NUM_THREADS=64` 解除預設 `2` 執行緒上限）。
  - Python：`.venv/bin/python`（Python `3.12.16`、LightGBM `4.6.0`、pandas `2.2.3`、NumPy `2.1.3`、SciPy `1.18.1`、scikit-learn `1.6.0`）。
  - 斷言驗證指令：
    ```bash
    .venv/bin/python -c "import pandas as pd; from src.cv_stratified import compute_climate_regions, build_stratified_view_a_folds, summarize_view_a_folds; tr=pd.read_csv('data/raw/train.csv'); te=pd.read_csv('data/raw/test.csv'); rm=compute_climate_regions(te); assert pd.Series(rm).value_counts().sort_index().to_dict()=={1:2,2:50,3:19,4:11,5:35,6:21,7:27,8:35}; s1=build_stratified_view_a_folds(tr,rm,True); s2=build_stratified_view_a_folds(tr,rm,False); print('OK', len(s1['folds']), len(s2['folds']))"
    ```
  - 完整實驗指令（總耗時 `27m43s` / `1661.24s`）：
    ```bash
    OMP_NUM_THREADS=64 .venv/bin/python src/compare_viewa_splits.py --n-jobs 64
    ```

---

## 5. 實驗結果

### 5.1 彙總比較（Pooled OOF MAE、各折穩定度與訓練時間）

| 切分方式 | 模式 | Pooled Weighted MAE | 室溫 (0.4) | 冷氣 (0.2) | 暖氣 (0.2) | 風扇 (0.2) | Fold 平均 | Fold Std (`ddof=0`) | Fold 極差 | 耗時 (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `old_viewA` | `fixed_300` | 1.61335 | 0.97599 | 0.57265 | 2.35714 | 3.18498 | 1.61445 | 0.25088 | 0.75519 | 191.47 |
| `region_only_viewA` | `fixed_300` | 1.63447 | 0.98509 | **0.56158** | 2.37488 | 3.26568 | 1.63451 | **0.14623** | **0.37397** | 189.37 |
| `region_load_viewA` | `fixed_300` | 1.61618 | 0.98368 | 0.56869 | 2.35826 | 3.18658 | 1.61064 | 0.15209 | 0.45184 | 193.40 |
| `old_viewA` | `taes` | 1.58102 | 0.91227 | 0.57223 | 2.34433 | **3.16398** | 1.58209 | 0.25476 | 0.76618 | 346.85 |
| `region_only_viewA` | `taes` | 1.60139 | 0.91103 | **0.56224** | 2.38641 | 3.23622 | 1.60146 | **0.14399** | **0.34517** | 341.57 |
| `region_load_viewA` | `taes` | **1.57775** | **0.90221** | 0.56797 | **2.33941** | 3.17695 | **1.57162** | 0.17166 | 0.50477 | 375.13 |

### 5.2 各折 Weighted MAE 與 TAES `best_iteration_` 分布

| 切分方式 | 模式 | Fold 0–4 Weighted MAE | `indoor` 樹數 (mean / std / min-max) | `heat` 樹數 (mean / std / min-max) | `fan` 樹數 (mean / std / min-max) |
| --- | --- | --- | --- | --- | --- |
| `old_viewA` | `fixed_300` | `[1.28147, 1.54229, 1.70647, 1.50539, 2.03665]` | `300` | `300` | `300` |
| `region_only_viewA` | `fixed_300` | `[1.43276, 1.80672, 1.78061, 1.51138, 1.64107]` | `300` | `300` | `300` |
| `region_load_viewA` | `fixed_300` | `[1.84839, 1.65410, 1.64475, 1.50943, 1.39655]` | `300` | `300` | `300` |
| `old_viewA` | `taes` | `[1.24413, 1.50274, 1.67802, 1.47523, 2.01031]` | `956.2 / 193.02 / 768–1324` (`[940, 1324, 843, 906, 768]`) | `335.6 / 248.49 / 31–766` (`[31, 766, 386, 327, 168]`) | `195.4 / 96.35 / 94–354` (`[97, 201, 231, 94, 354]`) |
| `region_only_viewA` | `taes` | `[1.41665, 1.76182, 1.75242, 1.45759, 1.61883]` | `1010.6 / 264.39 / 661–1461` (`[661, 927, 1095, 1461, 909]`) | `263.8 / 102.63 / 91–384` (`[319, 91, 314, 211, 384]`) | `171.2 / 112.55 / 94–393` (`[393, 133, 95, 141, 94]`) |
| `region_load_viewA` | `taes` | `[1.84760, 1.60587, 1.61554, 1.44625, 1.34283]` | `1074.2 / 455.03 / 436–1839` (`[436, 1190, 964, 1839, 942]`) | `287.8 / 171.83 / 134–596` (`[134, 596, 232, 136, 341]`) | `198.6 / 38.48 / 152–256` (`[152, 190, 256, 167, 228]`) |

（三者 `cooling_energy` 於 TAES 模式皆依設定固定 `400` 棵樹。）

### 5.3 Test Q4 預測統計與差異對照（TAES）

1. **`old_viewA` 跨機完全重現驗證**：在 Linux Xeon 64 執行緒跑出的 `old_viewA | taes` 與原 macOS M3 產出之 `submissions/lightgbm_all_v2_viewA_5fold_taes.csv`（LB `1.93369`）逐列比較，四目標 **MAD 全為 `0.00000`**（Pooled OOF 同為 `1.58102`），確認特徵與訓練流程完全一致。
2. **Test Q4 四目標預測均值**：
   - `old_viewA`（LB `1.93369`）：`indoor=70.32824, cool=0.89032, heat=1.15301, fan=4.89691`
   - `region_only_viewA`：`indoor=70.26218, cool=0.89462, heat=1.19316, fan=4.94373`
   - `region_load_viewA`：`indoor=70.33304, cool=0.89200, heat=1.21110, fan=4.93275`
3. **與原 LB `1.93369` 基準之逐列 MAD / 均值差**：
   - `region_only_viewA` vs `old_viewA`：`indoor MAD=0.12194 (-0.06606)`、`cool MAD=0.08008 (+0.00430)`、`heat MAD=0.16062 (+0.04015)`、`fan MAD=0.25568 (+0.04683)`。
   - `region_load_viewA` vs `old_viewA`：`indoor MAD=0.10560 (+0.00481)`、`cool MAD=0.07702 (+0.00167)`、`heat MAD=0.17507 (+0.05809)`、`fan MAD=0.26924 (+0.03584)`。
   - `region_load_viewA` vs `region_only_viewA`：`indoor MAD=0.12469`、`cool MAD=0.08102`、`heat MAD=0.16139`、`fan MAD=0.21320`。
4. **Kaggle Leaderboard 實測結果**：
   - `submissions/lightgbm_all_v2_region_load_5fold_taes.csv`（Submission ref `59375040`）實測 Public Score = **`1.91667`**（相較完全相同特徵與超參數、僅差切法的原版 `1.93369` 再降 **`-0.01702`**，驗證分層 CV 穩定 Early Stopping 對未見過 Q1 住戶的泛化增益）。

---

## 6. 結論與判讀

1. **換切分確實顯著改變 CV 穩定度與絕對基準**：
   - 嚴格均勻分配 8 個氣候區後，5 折標準差由 `0.25088`（fixed 300）/ `0.25476`（TAES）大幅下降至 **`0.14623` / `0.14399`**（`region_only`）與 **`0.15209` / `0.17166`**（`region_load`），降幅約 **33%–43%**，極差由 `0.766` 縮至 `0.345–0.505`。
   - `region_only_viewA` 的 Pooled MAE（`1.63447` / `1.60139`）比 `old_viewA` 高約 `+0.020`，反映出原切法僅因 Fold 0 集中了低耗能住戶且 Fold 2 塞入較多冷區戶而造成的難度偏移；只靠外生氣候區分層仍難均分同區內個別住戶的高耗能習慣（例如 Fold 4 暖氣均值仍達 `5.26`）。
2. **`region_load_viewA` 兼顧均衡與更高精度，建議作為後續 P0–P4 統一主 CV**：
   - 在相同特徵與超參數下，`region_load_viewA + TAES` 的 Pooled OOF Weighted MAE 降至 **`1.57775`**（優於 `old_viewA` 的 `1.58102`），其中室溫降至 **`0.90221`**、暖氣降至 **`2.33941`**，且 Kaggle LB 實測由 `1.93369` 進一步降至 **`1.91667`**（`-0.01702`）。
   - 更關鍵的是修正了 Early Stopping：消除 `old_viewA` Fold 0 `heating_energy` 僅停在 `31` 棵樹的早衰問題（最低升至 `134` 棵樹，標準差 `248.49 -> 171.83`），且讓 `fan_energy` 早停步數標準差從 `96.35` 銳減至 **`38.48`**（`152–256` 棵樹）。
3. **限制與後續注意**：
   - 氣候分群 `R1`–`R8` 基於 `test.csv` 4,416 步純外生室外溫度計算，未含任何目標值；`region_load_viewA` 使用 Q1 住戶總暖氣/風扇決定折別（同標準 `StratifiedKFold` 精神），訓練過程維持嚴格跨戶隔離。
   - 純外生分層檔 `submissions/lightgbm_all_v2_region_only_5fold_taes.csv` 亦已備妥，如有需要可進一步上傳比對純外生切分與 `region_load` 之 LB 差異。
