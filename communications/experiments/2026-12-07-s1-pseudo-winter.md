# Stage 1 冬季合成資料（Pseudo-Label）補齊非 Q1 住戶

- 日期：2026-12-07
- 分支：`exp/hvac-dag-p2`
- 程式：[src/s1_pseudo_winter.py](../../src/s1_pseudo_winter.py)
- 結果：
  - [results/s1_pseudo_winter/main/](../../results/s1_pseudo_winter/main/)：View A、VA_SM、View C。
  - [results/s1_pseudo_winter/va_fix/](../../results/s1_pseudo_winter/va_fix/)：修正版 View A 與 test。
  - 每個 teacher 各有 `<teacher>.json` 與 log；預測檔 `<teacher>_preds.npz` 留在各節點的 `/var/tmp/b13902103/s1_pseudo*/`，未入庫。
- 前置：[Stage 1 住戶 ID 消融](2026-12-07-stage1-household-id-ablation.md)發現，heating 的 Q1／非 Q1 偏差幾乎全部來自 `household_id`。

## 1. 目的

134 戶非 Q1 住戶在 train 裡只有 4–9 月的資料：每戶 heat>0 的列數中位數為 1，只有 19 戶 ≥50 列。帶 ID 的模型會把它們「不開暖氣」的歷史帶到冬天。

依使用者的構想，用已知特性與已訓練的模型替這些住戶生成冬季資料，再讓帶 ID 的模型用完整資料訓練。本實驗比較三種標籤來源（teacher）及其平均，並與不加合成資料的模型比較。

## 2. 方法

- **Student**：Stage 1 routed heating 特徵（86 欄，含 `household_id`）。參數如下，未列者沿用 LightGBM 預設：
  - L1 LightGBM：`learning_rate=0.05`、`num_leaves=31`、`colsample_bytree=0.8`、`subsample=0.8`、`subsample_freq=1`、`random_state=42`
  - 樹數上限 2000、早停 50 輪；`ES_MODE=inner`（內層 holdout 早停，再以全部 fit 列重訓）。
  - 合成列只加入早停的訓練集與重訓，不放進早停的 eval set；樣本權重真實列為 1，合成列為 w ∈ {0.5, 1.0}。
- **合成列的輸入**（真實特徵，不含標籤）：
  - 目標住戶 = test 住戶中，在該折 fit 列裡沒有 Q1 列的住戶。
  - 目標住戶在 test Q4 的列，每 4 列取 1 列（每 2 小時一列，`--test-stride 4`），每折約 13–16 萬列。
  - VA_SM 另外加入驗證戶被遮住的 Jan–May train 列（只取輸入，約 6.8 萬列）。
- **Teacher**（每折只用 fit 列訓練）：
  - `nohh`：`make_symmetric_nohh_df` 特徵（去掉 ID 與 10 個指紋欄，加入 `climate_region`），L1 LightGBM，固定 375 棵，colsample 0.7。
  - `donor`：
    - 先以帶 ID 的 L1 LightGBM（375 棵，colsample 0.8）在 fit 列上訓練。
    - 對每個目標住戶，從 fit 中有 Q1 列的住戶挑 5 個捐贈戶：優先同氣候區（同區少於 5 戶時改用全部）；距離是標準化後的歐氏距離，比較 7 個每戶常數指紋（`hh_peak_utc_hour`、`hh_cool_sp_mean`、`hh_heat_sp_mean`、`hh_deadband_med`、`hh_cool_sp_std`、`hh_heat_sp_std`、`hh_outdoor_mean`）加上無洩漏的夏季冷氣斜率（`compute_sym_cool_per_deg`，只用 fit 列）。
    - 把合成列的 `household_id` 換成各捐贈戶後預測，5 個結果取平均。
  - `phys`：`k_hh·max(0, HSP − T_out)`，其中 `k_hh = (Σheat_hh + M·k_region) / (Σhdh_hh + M)`，M=500，係數由 fit 列（全年）估計，標籤截斷在 [0, 60]。
  - `blend`：三者平均。
- **驗證**：
  - View A：依氣候區分層，5 折住戶切分，評分 Q1 列。
  - **VA_SM（主要指標）**：`build_summer_masked_view_a_folds`，驗證戶的 Jan–May 列從 fit 中移除，評分其 Q1 列。模擬「只見過夏天的住戶」。
  - View C：以 9 月評分。
  - **修正版 View A（`va_fix`）**：被評分的住戶不加合成列，與 test 時 66 戶 Q1 住戶不加合成列的情況一致。
    - 原版 `va` 讓被評分的新住戶也分到合成列，等於拿 teacher 標籤去學被評分的那些住戶，無法檢查「有冬季資料的住戶是否受傷」。這個疏失是執行中發現的，因此另跑了 `va_fix`。
  - Test：取 View A（`va` 或 `va_fix`）五折模型對 test 的平均預測；Audit B 使用 `compute_audit_b_test_gap` 的 30–50°F 溫帶。
- **洩漏檢查**（assert）：
  - 被遮住的列不在 fit 中。
  - 捐贈戶必須是 fit 中有 Q1 列的住戶。
  - 合成列不進入早停的 eval set。

## 3. 執行

```bash
ES_MODE=inner OMP_NUM_THREADS=48 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python src/s1_pseudo_winter.py --teacher <none|nohh|donor|phys|blend> --out-dir /var/tmp/b13902103/s1_pseudo --n-jobs 48
# 修正版 View A
... --teacher <nohh|donor|phys|blend> --views va_fix --out-dir /var/tmp/b13902103/s1_pseudo_vafix
```

- 主批次：none→ws3、nohh→ws4、donor→ws6、phys→ws9、blend→ws10。
- `va_fix` 批次：nohh→ws2、donor→ws3、phys→ws5、blend→ws8。
- 每個 teacher 約需 47–73 分鐘。

## 4. 結果（heating pooled MAE／偏差 = 預測 − 真值）

| 組別 | VA_SM | 修正版 View A | 原版 View A | View C | test 平均 | 30–50°F q1 / nonq1 | 差距 |
|---|---|---|---|---|---|---|---|
| none | 2.76506 / −2.05 | 2.38090 / −1.41 | 2.38090 | 0.08704 | 1.4229 | 3.198 / 1.778 | −44.4% |
| nohh w=0.5 | **2.62466 / −1.20** | 2.43298 / −1.51 | 2.45350 | 0.08737 | 1.6752 | 2.966 / 2.305 | −22.3% |
| nohh w=1.0 | **2.62458 / −1.21** | 2.51506 / −1.63 | 2.47288 | 0.08740 | 1.6498 | 2.757 / 2.310 | −16.2% |
| donor w=0.5 | 2.86795 / −1.50 | 2.51805 / −1.67 | 2.60864 | 0.08760 | 1.5703 | 2.684 / 2.253 | −16.0% |
| donor w=1.0 | 2.86818 / −1.51 | 2.55960 / −1.73 | 2.68847 | 0.08684 | 1.5036 | 2.499 / 2.172 | −13.1% |
| phys w=0.5 | 3.06854 / −2.52 | 2.58609 / −1.95 | 2.68721 | 0.08700 | 0.9462 | 2.407 / 1.145 | −52.4% |
| phys w=1.0 | 3.05509 / −2.56 | 2.70659 / −2.08 | 2.78451 | 0.08700 | 0.8952 | 2.161 / 1.064 | −50.8% |
| blend w=0.5 | 2.78297 / −1.73 | 2.54303 / −1.76 | 2.56831 | 0.08700 | 1.3700 | 2.581 / 1.890 | −26.8% |
| blend w=1.0 | 2.78621 / −1.75 | 2.61955 / −1.88 | 2.62091 | 0.08700 | 1.2964 | 2.370 / 1.747 | −26.3% |

（none 沒有合成列，所以修正版 View A 與原版相同。Test 欄位取自 `va_fix`；none 取自 `va`。）

**Teacher 標籤本身的品質**：直接拿標籤和 VA_SM 被評分列的真值比較（143,923 列）：

| Teacher | MAE | 偏差 |
|---|---|---|
| nohh | 2.61262 | −1.17 |
| donor | 2.84822 | −1.50 |
| phys | 3.07953 | −2.54 |
| blend | 2.75449 | −1.74 |

VA_SM 依室外溫度分段（MAE／偏差）：

| 組別 | <20°F | 20–25 | 25–35 | 35–50 |
|---|---|---|---|---|
| none | 9.32 / −4.76 | 7.70 / −4.80 | 6.10 / −3.90 | 4.27 / −3.31 |
| nohh w=1.0 | 8.58 / −1.50 | 6.71 / −1.67 | 5.36 / −1.10 | 4.12 / −2.08 |
| phys w=1.0 | 11.61 / −10.98 | 9.57 / −8.92 | 7.10 / −6.34 | 4.46 / −3.72 |

## 5. 解讀

1. **對「只見過夏天的住戶」，nohh 合成資料有大幅改善。**
   - VA_SM 由 2.765 降到 2.625（−0.140），冷天偏差由 −4.8 縮小到 −1.5。
   - test 的 Q1／非 Q1 差距由 −44% 縮小到 −16% 至 −22%。
2. **但 student 只是學到 teacher 的水準，沒有超越 teacher。**
   - nohh teacher 的標籤直接拿來評分是 2.6126，student 是 2.6246。
   - 換言之，這等於「對這些住戶直接使用 nohh 模型」。P3 的 EB 混合已經依暖氣曝光量，把非 Q1 住戶導向無 ID 模型，所以合成資料在 Stage 1 看到的增益，大部分已經包含在 P3 現行做法裡。
3. **合成資料會傷害有冬季資料的住戶。**
   - 修正版 View A 中，所有 teacher 都變差：+0.052（nohh w=0.5）到 +0.326（phys w=1.0）。
   - test 上 Q1 住戶 30–50°F 的預測平均也全部下降（3.198 → 2.16–2.97）。
   - 差距縮小有一部分來自「把 Q1 住戶往下拉」，而不只是把非 Q1 住戶往上修。
   - 原因：teacher 標籤整體偏低（−1.2 到 −2.5），十幾萬列合成資料改變了模型共用的冬季關係。
   - 這裡被評分的住戶在訓練中沒見過；test 的 Q1 住戶則有自己的 ID 與 Q1 資料，受影響的程度可能較小，但目前沒有視角能量測。
4. **donor 與 phys 都比 nohh 差。**
   - donor：換 ID 後預測，得到的是捐贈戶冬季行為的平均，比無 ID 模型更不準（2.848 vs 2.613）。
   - phys：用全年資料估計的係數嚴重低估冷天（<20°F 偏差 −11），而且是線性的 `k·hdh`，沒有開／關的區分，表示這個物理形式不適合當標籤。
   - blend 被 phys 拖累。
5. w=0.5 與 w=1.0 在 VA_SM 幾乎相同；w 越大，修正版 View A 受傷越多。

## 6. 結論與下一步

- 不採用「把合成資料加進帶 ID 的模型」。最好的 nohh 合成資料只能把非 Q1 住戶拉到 nohh teacher 的水準，同時傷到有冬季資料的住戶。這個收益用「依住戶類型分流」就能直接取得，不需要合成資料；P3 的 EB 已經在做分流。
- 真正的瓶頸是 **無 ID 模型本身在冷天低估**：VA_SM 被評分列的偏差 −1.17，Audit B 剩下的 −20% 也來自這裡。建議下一步改善 nohh 模型的冷天校準，例如：
  - 依溫帶做殘差校正；
  - 用 Q1 住戶的冬季資料，學習「夏季行為 → 冬季暖氣」的對應。
- 不產生提交檔。

## 7. 限制

- 只做 heating、Stage 1 層級，沒有接進 P2.5／P3。
- 每個 teacher 的設定只有一組，沒有掃描：teacher 樹數、k=5、M=500、stride 4。
- 單一種子。
- VA_SM 的合成列包含被評分列本身的輸入（不含標籤），相當於 test 上使用 Q4 的輸入。
