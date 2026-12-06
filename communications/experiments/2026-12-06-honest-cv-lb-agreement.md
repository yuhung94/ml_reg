# 實驗紀錄：誠實驗證（內層早停）與各 CV 視角對 Kaggle LB 的一致性檢驗

- **日期**：2026-12-06
- **Git 分支**：`exp/hvac-dag-p2`
- **程式**：[src/honest_cv.py](../../src/honest_cv.py)
- **結果**：[results/honest_cv/](../../results/honest_cv/)（每組設定 × 視角 × 早停模式一個 JSON，`summary.json` 為彙整，`logs/` 為執行輸出）
- **前置**：[程式碼審查](../analysis/2026-12-06-code-review-leakage-audit.md) 的 F1（在評分 fold 上早停）與 F2（View A 偏樂觀、與 LB 方向相反）

## 目的

1. 量化「在被評分的驗證 fold 上早停」造成的樂觀偏差。
2. 找出哪一個驗證視角的排序與 Kaggle public LB 一致，作為之後決策的依據。

檢驗對象是 6 組有實際 LB 分數、只有特徵與正則化不同的單層 LightGBM 設定，外加 1 組新的消融。

## 資料與切分

- 資料：`data/raw/train.csv`（1,315,200 列）。`test.csv` 只用來建立外生特徵與氣候區，不使用任何目標。
- 視角（全部只用 train）：

| 視角 | fit | 驗證 | 內層早停 fit / 驗證（只取自 fit 列） |
|---|---|---|---|
| **A** | View A `region_load`：8 氣候區分層 5-fold；fit = 驗證戶 Q1 以外的全部列 | 驗證戶的 Q1 | 下一個 fold（(k+1) mod 5）住戶的 Q1 作為內層驗證，其餘 fit 列作為內層 fit |
| **B** | Apr–Sep（所有住戶） | Jan–Mar（66 戶） | 內層 fit 用 May–Sep，內層驗證用 April |
| **C** | Jan–Aug | September | 內層 fit 用 Jan–Jul，內層驗證用 August |

- 每個切分都有 assert：fit 與驗證不重疊，且內層集 ⊂ fit。

## 早停模式

- `val`：沿用舊 TAES，在被評分的驗證 fold 上早停。
- `inner`：在內層集上早停，取得 `best_iteration` 後用整個 fit 重新訓練同樣樹數，再預測驗證列。
- 兩種模式的樹數預算都沿用 `TAES_CFG`：indoor、heat、fan 為上限 2000 樹、patience 50；cooling 固定 400 樹不早停。
- 指標：每列預測的 pooled WMAE，權重 `[0.4, 0.2, 0.2, 0.2]`；目標缺值的列不計。

## 模型與超參數

- 每個目標各訓練一個 `LGBMRegressor`：`objective="regression_l1"`、`learning_rate=0.05`、`num_leaves=31`、`force_col_wise=True`、`random_state=42`、`verbosity=-1`。
- `*_reg` 設定加上 `colsample_bytree=0.8, subsample=0.8, subsample_freq=1`；其餘設定為 `1.0 / 1.0 / 0`。
- 其他參數沿用 LightGBM 4.6.0 預設值。
- 能源預測截斷到 ≥ 0。

## 特徵設定

沿用 `src/fe_v3_experiment.py` 的 `build_v3_feature_store` / `assemble_recipe`，以及 `baseline.features`、`hvac_features_experiment.make_features`：

| 設定 | 特徵數 | 內容 | LB |
|---|---|---|---|
| `baseline` | 11 | `baseline.features()` | 2.15367 |
| `hvac_all` | 18 | `make_features()` | 2.10320（5-fold TAES） |
| `all_v2` | 63 | v2 全部特徵（含 `dayofyear`、`doy_cos`） | 1.91667 |
| `v3_q4_doy_reg` | 63 | 天氣補缺、Q4 住戶畫像、含 `dayofyear`，加正則化 | 1.90012 |
| `v2_nodoy_reg` | 62 | v2 去掉 `dayofyear`，加正則化（目前鎖定的底座） | 1.84887 |
| `v3_clim_q4_nodoy_reg` | 65 | 天氣補缺、氣候區與 MDS、Q4 住戶畫像、去掉 `dayofyear`，加正則化 | 1.84985 |
| `v2_nodoy_nocos_reg` | 61 | `v2_nodoy_reg` 再去掉 `doy_cos`（新消融，見追加） | 1.85682 |

檢查：`A_val` 重現了舊紀錄的分數（`1.57775 / 1.56116 / 1.57458 / 1.57596`），因此兩種早停模式可以直接比較。

## 執行

- 環境：Python 3.12.16、lightgbm 4.6.0、pandas 2.2.3、numpy 2.1.3。
- ws8 執行 4 組、ws10 執行 3 組，每組一個 process，`--n-jobs 32`、`OMP_NUM_THREADS=32`。
- 執行時間：A 每種模式約 5–25 分鐘，B、C 各約 1–2 分鐘。

```bash
python src/honest_cv.py run --config v2_nodoy_reg --views A,B,C --modes val,inner --out-dir results/honest_cv --n-jobs 32
python src/honest_cv.py report --out-dir results/honest_cv
```

## 結果

### 各設定的 WMAE

| 設定 | LB | A_val | A_inner | B_val | B_inner | C_val | C_inner |
|---|---|---|---|---|---|---|---|
| baseline | 2.15367 | 1.66804 | 1.71928 | 1.71310 | 1.71269 | 1.98423 | 1.99453 |
| hvac_all | 2.10320 | 1.63781 | 1.67362 | 1.65765 | 1.69050 | 1.91732 | 1.92790 |
| all_v2 | 1.91667 | 1.57775 | 1.59754 | 1.58691 | 1.59771 | 1.81426 | 1.85023 |
| v3_q4_doy_reg | 1.90012 | 1.56116 | 1.59293 | 1.53894 | 1.54367 | 1.76837 | 1.76051 |
| v2_nodoy_reg | 1.84887 | 1.57458 | 1.60442 | 1.56274 | 1.63740 | 1.77832 | 1.77736 |
| v3_clim_q4_nodoy_reg | 1.84985 | 1.57596 | 1.59260 | 1.55618 | 1.61436 | 1.78607 | 1.78434 |
| v2_nodoy_nocos_reg | 1.85682 | 1.57524 | 1.60198 | 1.54563 | 1.54368 | 1.80129 | 1.78815 |

### 與 LB 的一致性（6 組有 LB 的設定）

| 欄位 | Spearman | Kendall | Pearson |
|---|---|---|---|
| A_val | 0.829 | 0.733 | 0.958 |
| A_inner | 0.657 | 0.600 | 0.961 |
| B_val | 0.771 | 0.600 | 0.957 |
| B_inner | 0.486 | 0.333 | 0.781 |
| C_val | 0.829 | 0.733 | 0.973 |
| C_inner | 0.829 | 0.733 | 0.956 |

### 關鍵比較：`v2_nodoy_reg` 減 `v3_q4_doy_reg`

LB 上拿掉 `dayofyear` 好了 −0.05125。各視角的差值如下，正值代表該視角認為拿掉後變差：

| A_val | A_inner | B_val | B_inner | C_val | C_inner |
|---|---|---|---|---|---|
| +0.0134 | +0.0115 | +0.0238 | +0.0937 | +0.0099 | +0.0169 |

## 解讀

1. **在驗證 fold 上早停的樂觀偏差已證實。** View A 改用內層早停後變差 +0.017～+0.051（平均約 +0.03）；View C 變化較小，且有正有負。各 fold 選到的樹數非常不穩，例如 `v3_q4_doy_reg` A_inner 的 heat 為 27–469 樹。View C 的 heating 不論哪種模式都只選 1–4 樹，因為 9 月幾乎沒有暖氣，早停沒有意義。
2. **沒有任何視角能偵測到 `dayofyear` 的傷害。** 六個欄位全部判錯方向。可能原因：test 的 `dayofyear`（274–365）落在訓練範圍之外，樹會把它當成 9 月底處理，而冬季行為只學在 `doy < 90` 的 66 戶 Q1 資料上，無法透過日期轉移到 Q4。B、C 視角往外推時落在相鄰月份的邊界，而相鄰月份正好與驗證期相近，所以 `dayofyear` 在 CV 中看起來無害甚至有益；在 Jan–Sep 範圍內無法重現這種「目標季節在日期軸另一端」的外推。**結論：日期單調特徵（`dayofyear`、`id`、絕對時間）不能靠 CV 驗證，應直接以規則禁止。**
3. **內層早停沒有提高與 LB 的排序一致性。** n=6 時排序差異只取決於少數幾對；Pearson 約 0.96，主要由 baseline 到 v2 的大差距撐起。內層早停的價值在於去掉樂觀偏差、讓絕對值更接近真實，而不是改善排序。B_inner 最差，因為只用 April 單月早停，選到的樹數很不穩定（indoor 257 對 1547）。
4. **絕對水準：** 在 `v2_nodoy_reg` 上，C（1.777）最接近 LB（1.849），A_inner（1.604）仍低估約 0.25。
5. **`doy_cos` 消融的結果互相矛盾。** 拿掉後 B 大幅改善（fan 3.23 → 2.92），A_inner 小幅改善（−0.002），C 變差（+0.011）。B 中 Q1 的 `doy_cos` 落在 Apr–Sep 訓練範圍之外，但 test 的 Q4 有 66 戶 Q1 的鏡像值可對應，所以 B 對 `doy_cos` 的懲罰不能代表 test。需要用 LB 驗證。

## 對 VA_SM 的處置

VA_SM 的上游沒有遮蔽（cooling 直接複製 View A，見審查 F3）。要正確修復，必須用遮蔽後的 fold 重跑 Stage 1 → P2.5 → Kalman → rollout，成本等同重做整條鏈。View B 本身已是「沒有任何住戶有同季目標」的設定，比 VA_SM 更嚴格，因此建議**停用 VA_SM，不再作為守門指標**。

## 限制與未完成

- 只檢驗了單層 LightGBM 設定。P1 以後的 champion 無法用新協定重評，因為 Stage 2/3 champion 的組裝程式不在 repo 中（審查 F7）。
- n=6，且 LB 只用 public 部分，排序相關係數的不確定性很大。
- 內層早停的切分方式（下一個 fold、April、August）是設計選擇；固定樹數方案尚未測試。

## 建議

1. 立即禁止 `dayofyear`、`id` 等日期單調特徵；對 `doy_cos` 用一次 LB 提交確認（`v2_nodoy_nocos_reg` 與 `v2_nodoy_reg` 對照）。
2. 早停改為固定樹數，或至少使用內層集；不要再在評分 fold 上早停。heating 不可用 9 月早停。
3. 決策時以 C（前向）為主、A_inner 為輔；任何 CV 改善小於約 0.01 一律視為雜訊；涉及日期或季節轉移的改動，只能以 LB 驗證。

## 追加：`doy_cos` 消融的 LB 驗證

- **目的**：用一次 LB 提交解開 `doy_cos` 消融在各視角間的矛盾（上方解讀第 5 點）。這是 P0 層級的單層 LightGBM 消融，不影響 P1–P4 鏈。
- **程式**：在 [src/fe_v3_experiment.py](../../src/fe_v3_experiment.py) 加入 `--drop`（逗號分隔，從 base 特徵中移除指定欄位；欄位不存在時報錯）。其餘流程與 `v2_nodoy_reg` 原本的提交相同：View A `region_load` 5-fold TAES，test 預測取 5 個 fold 模型的平均，再跑 View C。
- **指令**（ws8，Python 3.12.16、lightgbm 4.6.0，約 10 分鐘）：

```bash
OMP_NUM_THREADS=64 python src/fe_v3_experiment.py --mode submit --name v2_nodoy_nocos_reg \
  --no-impute --hhprof combined --no-doy --drop doy_cos \
  --colsample 0.8 --subsample 0.8 --subsample-freq 1 --n-jobs 64 \
  --out-json results/fe_v3/submit_v2_nodoy_nocos_reg.json
kaggle competitions submit -c ntu-115-1-ml-learning-tech-reg-game \
  -f submissions/lightgbm_v2_nodoy_nocos_reg_region_load_5fold_taes.csv \
  -m "P0 ablation: v2_nodoy_reg minus doy_cos (61 feats, VA 1.57524 / VC 1.80129)"
```

- **產出**：
  - `submissions/lightgbm_v2_nodoy_nocos_reg_region_load_5fold_taes.csv`：883,200 列，欄位與 id 順序與 `sample_submission.csv` 一致，沒有缺值。
  - [results/fe_v3/submit_v2_nodoy_nocos_reg.json](../../results/fe_v3/submit_v2_nodoy_nocos_reg.json)
  - View A 1.57524、View C 1.80129，與 `honest_cv` 的 A_val、C_val 一致。
- **Test 預測均值**（對照 `v2_nodoy_reg`）：
  - indoor 70.211 對 70.018（偏暖 +0.19°F，方向與 `dayofyear` 造成的暖偏差相同）
  - cooling 0.862 對 0.852
  - heating 1.400 對 1.402
  - fan 4.869 對 4.946
- **結果**：Kaggle public LB **1.85682**（Ref `59448881`），比 `v2_nodoy_reg` 的 1.84887 差 **+0.00795**。**`doy_cos` 應保留。**
- **各視角的方向判斷**（nocos − nodoy，正值代表該視角認為拿掉後變差；LB 為 +0.008）：

| A_val | A_inner | B_val | B_inner | C_val | C_inner |
|---|---|---|---|---|---|
| +0.0007 | −0.0024 | −0.0171 | −0.0937 | +0.0230 | +0.0108 |

  只有 View C 兩種模式都判對；A 近乎持平；B 大幅判錯，證實 B 對季節相位特徵的判斷不能代表 test。
- **7 組有 LB 設定的 Spearman**：
  - C_val、C_inner 各 0.786
  - A_val 0.750
  - B_val 0.643
  - A_inner 0.536
  - B_inner 0.393
- **結論**：以 View C 為主要決策視角的建議更有根據。季節相關的特徵改動不採信 View B。
