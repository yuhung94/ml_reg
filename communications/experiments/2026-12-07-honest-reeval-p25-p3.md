# 實驗紀錄：P2.5 / P3 champion 的誠實早停重評

- **日期**：2026-12-07
- **Git 分支**：`exp/hvac-dag-p2`
- **前置**：
  - [Stage 2 / 3 重評](2026-12-07-honest-reeval-stage23.md)：本次的輸入，沿用其兩個重跑根目錄。
  - [程式碼審查](../analysis/2026-12-06-code-review-leakage-audit.md)：F1（在評分 fold 上早停）、F4（在同一份 OOF 上反覆挑選）。
- **程式**：
  - [src/reeval_p25_p4.sh](../../src/reeval_p25_p4.sh)：依階段執行，可單機或分片。
  - [src/reeval_p3_dist.sh](../../src/reeval_p3_dist.sh)：把 P3 分散到多台機器。
  - [src/reeval_compare_p25_p3.py](../../src/reeval_compare_p25_p3.py)：比較各組結果。
  - 修改：
    - [src/p25_episode_trajectory.py](../../src/p25_episode_trajectory.py)
    - [src/p3_kalman_symmetry_pseudo.py](../../src/p3_kalman_symmetry_pseudo.py)
    - [src/p4_gbdt_models.py](../../src/p4_gbdt_models.py)
    - [src/p4_pytorch_seq.py](../../src/p4_pytorch_seq.py)
    - [src/p4_ensemble.py](../../src/p4_ensemble.py)
- **結果**：[results/honest_reeval/p25_p3_compare.json](../../results/honest_reeval/p25_p3_compare.json)

## 目的

1. 把 Stage 2 / 3 的誠實早停重評往下延伸到 P2.5 與 P3，量化每一層 champion 的樂觀偏差。
2. 檢查「誠實 View C」是否仍與 Kaggle LB 對齊。
3. 依使用者指示，**P4（跨家族 ensemble）不重評**。不過 P4 的程式已經接好 `ES_MODE`，也做過 smoke test，見第 1 節。

## 1. 程式修改

| 位置 | 原行為 | `ES_MODE=inner` 的行為 |
|---|---|---|
| `p3._eval_split_taes_custom`（P3 `sym_heat` 的 sym-cool heating 模型；每 fold 自建特徵） | 在評分 fold 上早停 | 以 `es_policy.es_rows` 從 fit 列切出內層 holdout 早停，再用該樹數在全部 fit 列重訓。特徵由 fit 列建立，holdout 取自同一個 `x_f`。 |
| `p4_gbdt_models._fit_one_fold`（CatBoost、XGBoost） | 在評分 fold 上早停 | 同上。CatBoost 以 `get_best_iteration()+1` 棵樹重訓；XGBoost 以 `best_iteration+1` 棵樹重訓，且關閉早停。 |
| `p4_pytorch_seq._train_one_fold` | 依評分 fold 的 WMAE 挑最佳 epoch | 不做挑選，固定用最後一個 epoch（cosine 退火終點）。原紀錄的最佳 epoch 多在 8–10。 |

- `val` 模式（預設）在上述位置的行為與修改前逐行相同。
- 其餘 P2.5 / P3 的早停都經由已接好的 `_eval_split_taes_flexible`、`_eval_stage3_split`、`_fit_boundary_classifiers` 完成。
- 不受早停模式影響的部分：
  - Kalman dT 模型、rollout transition 模型、`s1_heat_nohh` 都是固定樹數。
  - 不過它們的輸入（上游 champion）會因早停模式不同而改變。

### 寫死的基準

- 新增 `p25.refresh_locked_s3(work_root)`：由 `s3_work/stage3_all4_champion_oof.npz` 重算 `LOCKED_S3_VA/VC`（四捨五入到 5 位）。
- 新增 `p3.refresh_locked_p25(work_root)`：由 `p25_work/p25_champion_summary.json` 覆寫 `LOCKED_P25_*`。
- 兩者都在各腳本的 `main()` 開頭呼叫，直接修改原 dict。
- 對原 scratch 根目錄執行時，重算值與寫死值完全相同，因此不影響原紀錄的重現。
- 這些基準決定：
  - P2.5 的 fan anchor 是否升級；
  - P2.5 是否匯出提交檔；
  - P3 Gate 1B（heating）的資格門檻。
- `LOCKED_S3_VC_KALMAN` 只用於列印，未改。

### 輸出隔離

- 所有階段都用 `--work-root` 指向重跑根目錄。
- P2.5 與 P3 的 `assemble` 加上 `--no-export-submissions`。
- `p4_ensemble.py` 新增 `--out-csv`；預設值不變，仍寫到 `submissions/p4_cross_family_ensemble_champion.csv`。

### Smoke test

- 在 ws10 以原紀錄產物、`ES_MODE=inner` 執行以下三項，都正常完成並走到重訓路徑：
  - `p4_gbdt_models.py --family xgboost --targets cooling_energy --smoke-test`
  - `p4_gbdt_models.py --family catboost --targets cooling_energy --smoke-test`
  - `p4_pytorch_seq.py --smoke-test`
- 測試輸出放在 `/var/tmp/b13902103/reeval/smoke`。其 `p4_work` 為獨立目錄，其他子目錄是指向原紀錄副本的 symlink。

## 2. 執行

- **輸入**：Stage 2 / 3 重評的兩個根目錄。
  - ws8 `/var/tmp/b13902103/reeval/val`（`ES_MODE=val`，對照組）
  - ws10 `/var/tmp/b13902103/reeval/inner`
- Stage 1 檔沿用原 scratch，與上一份紀錄相同。

**P2.5**：在各自主機上執行 `ES_MODE=<mode> NJ=24 src/reeval_p25_p4.sh <WORK> p25`，步驟如下：
1. 6 個 `stage2_ep` 平行跑。
2. 兩種 rollout（`hard_ep_reset`、`float_cont_ep_reset`）平行跑。
3. 跑 `stage3_fan_ep`。
4. `assemble --no-export-submissions`。

- 順序依原紀錄：原 rollout 在其他節點和 `stage3_fan_ep` 同時跑，看不到 `p25_fan_ep_oof.npz`。`val` 對照組完全重現了原本選中的組合與 View C，支持這個順序。
- 耗時：val 10:25–11:12，inner 10:25–11:34。瓶頸是 `p25_in_ep_dr_med`（約 30–50 分鐘）。

**P3**：在各自主機上執行 `ES_MODE=<mode> NJ=48 src/reeval_p3_dist.sh <WORK> H1 H2 H3 H4`。
- 4 個 Kalman v2 變體分到 4 台：
  - val：`kal_v1_repro`→ws3、`kal_v2_nohh`→ws5、`kal_v2_p25ep`→ws6、`kal_v2_p25ep_nohh`→ws8
  - inner：ws2、ws4、ws9、ws10
- 遠端節點用 `rsync -aL` 取得 `s2_work / s3_work / p25_work`；完成後把 `kal_var_*` 與 `kal_boosters_*` 拷回主機。
- 同一時間，主機跑 `s1_heat_nohh → sym_heat`。
- 之後在主機依序執行：`kalman_v2 --kalman-variant merge` → `refresh_fan` → `build_teacher` → `assemble --ignore-pseudo --no-export-submissions`。
  - 與原紀錄相同：pseudo-label 已被否決，不執行 `pseudo_gate / pseudo_prod`。
- 耗時：val 11:12–12:00，inner 11:34–12:29。

**比較**：
```bash
python src/reeval_compare_p25_p3.py --run recorded=<原 scratch> --run val=<val 根目錄> --run inner=<inner 根目錄> \
    --out results/honest_reeval/p25_p3_compare.json
```

**環境**：Python 3.12.16、lightgbm 4.6.0、xgboost 3.4.1、catboost 1.2.10、torch 2.15.0+cpu。工作站 ws2–ws6、ws8–ws10，每台 144 cores，與其他使用者共用。

## 3. 結果

### P2.5 champion

| | VA in | VA cool | VA heat | VA fan | **VA WMAE** | VC in | VC cool | VC heat | VC fan | **VC WMAE** | **VC + Kalman** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 紀錄值 | 0.81426 | 0.43148 | 2.08270 | 2.49678 | **1.32790** | 0.96488 | 2.76229 | 0.08457 | 3.45740 | **1.64680** | **1.63682** |
| 重跑 `val` | 0.81233 | 0.43173 | 2.08746 | 2.50254 | **1.32928** | 0.96488 | 2.76229 | 0.08457 | 3.45740 | **1.64680** | **1.63682** |
| 重跑 `inner` | 0.82268 | 0.43126 | 2.10638 | 2.52077 | **1.34075** | 0.96258 | 2.76374 | 0.08511 | 3.60995 | **1.67679** | **1.66713** |

- `val` 的 View C（直接預測與 Kalman）以及四個目標的選擇都與紀錄完全相同；View A 差 +0.0014。重建正確。
- `inner` 的選擇變了：
  - cooling 選 `roll_float_cont_ep_reset_d25_e70`
  - heating 選 `roll_hard_ep_reset_d70_e88`，不再與 layer 1 做 mix50
  - indoor 與 fan 的選擇不變
  - Kalman λ 仍為 0.25

### P3 champion

| | VA in | VA cool | VA heat | VA fan | **VA WMAE** | VC in | VC cool | VC heat | VC fan | **VC WMAE** |
|---|---|---|---|---|---|---|---|---|---|---|
| 紀錄值 | 0.78504 | 0.43148 | 2.08730 | 2.49077 | **1.31593** | 0.93696 | 2.76229 | 0.08422 | 3.45106 | **1.63430** |
| 重跑 `val` | 0.78671 | 0.43173 | 2.09212 | 2.49334 | **1.31812** | 0.93696 | 2.76229 | 0.08416 | 3.45106 | **1.63429** |
| 重跑 `inner` | 0.79304 | 0.43126 | 2.11320 | 2.52077 | **1.33026** | 0.93530 | 2.76374 | 0.08520 | 3.60995 | **1.66590** |

各次的選擇：

| | Kalman v2（Gate 1A） | heating（Gate 1B） | fan（Gate 2） | Audit B heating 30–50°F |
|---|---|---|---|---|
| 紀錄值 | `kal_blend_p25ep`，λ=(0.30, 0.30)，α=0.3 | `EB_K150_tau40` | `p3_mix50_roll` | −21.31% |
| `val` | 同左 | `EB_K300_tau40` | `p3_mix50_roll` | −20.10% |
| `inner` | 同左 | `EB_K150_tau40` | **`p25_fan_champ`（沿用 P2.5，不更新）** | −20.47% |

- **VA_SM 不可比**：`inner` 的 fan 沿用 P2.5，而 P2.5 沒有 VA_SM 專用的版本，用的是 VA 的 OOF。因此 `inner` 的 VA_SM WMAE（1.37718）低於紀錄值（1.39942）只是假象，不列入比較。
- **`val` 對照組**：
  - VC 與紀錄相同，差 −0.00001，來自 heating。
  - VA 差 +0.0022，來自 heating 選到 K300 及 fan 的微小差異。

### fan 為什麼在 `inner` 下被拒（P3 Wave 2）

| `refresh_fan` 零件 / 候選 | 紀錄值（VA / VC，VC 樹數） | `inner`（VA / VC，VC 樹數） |
|---|---|---|
| residual | 2.51749 / 3.58694（**1 棵樹**） | 2.54146 / 3.74850（1398 棵樹） |
| direct | 2.72383 / 3.58348（1982 棵樹） | 2.74942 / 3.72658（692 棵樹） |
| `p25_fan_champ` | 2.49678 / 3.45740 | 2.52077 / 3.60995 |
| `p3_mix50_roll` | **2.49077 / 3.45106**（勝出） | 2.51309 / **3.63011**（VC 輸 P2.5） |

- 原紀錄中，9 月的 residual 早停只選了 1 棵樹，等於由評分 fold 決定「不修正」。
- 改成以 8 月早停後，選到 1398 棵樹，9 月反而變差。
- 結果所有 P3 fan 候選在 View C 都輸給 P2.5 fan，Gate 2 退回 P2.5。**P3 Wave 2 的 fan 增益在誠實早停下不成立。**

### Test 預測的改變（相對紀錄值）

| | indoor | cool | heat | fan |
|---|---|---|---|---|
| P3 `inner` 平均絕對差 | 0.035 | 0.005 | 0.065 | 0.254 |
| P3 `inner` 平均差 | +0.012 | −0.000 | −0.002 | **−0.155** |
| P3 `val` 平均絕對差 | 0.007 | 0.003 | 0.042 | 0.073 |

fan 的差異較大，原因是 Wave 2 被拒、改用 P2.5 fan。

## 4. 與 LB 的對照

各 champion 的 LB 與 View C、View A：

| Champion | LB | 紀錄 VC | `inner` VC | 紀錄 VA | `inner` VA |
|---|---|---|---|---|---|
| Stage 3 Direct | 1.68806 | 1.65907 | 1.68851 | 1.35608 | 1.37460 |
| P2.5 Direct | 1.65101 | 1.64680 | 1.67679 | 1.32790 | 1.34075 |
| P2.5 + Kalman | 1.61464 | 1.63682 | 1.66713 | 1.32790* | 1.34075* |
| P3 | 1.59451 | 1.63430 | 1.66590 | 1.31593 | 1.33026 |

\* P2.5 的 Kalman 只作用在 test 與 View C，View A 與 P2.5 Direct 相同。

相鄰兩個 champion 之間的變化：

| 變化 | LB | 紀錄 VC | `inner` VC | 紀錄 VA | `inner` VA |
|---|---|---|---|---|---|
| S3 → P2.5 Direct | −0.03705 | −0.01227 | −0.01172 | −0.02818 | −0.03385 |
| P2.5 Direct → + Kalman | −0.03637 | −0.00998 | −0.00966 | — | — |
| P2.5 + Kalman → P3 | −0.02013 | −0.00252 | −0.00123 | −0.01197 | −0.01049 |

## 5. 解讀

1. **樂觀偏差（`inner` − 紀錄）**：
   - P2.5：VA +0.0129、VC +0.0300（Kalman 版 +0.0303）。
   - P3：VA +0.0143、VC +0.0316。
   - 與 Stage 3 的 +0.0294 幾乎相同。主要來源仍是 fan（VC +0.15）與 heating（VA +0.02）。也就是說，P2.5 / P3 本身沒有再增加明顯的早停偏差，偏差大多是從 Stage 3 繼承下來的。
2. **誠實 VC 與 LB 只在 Stage 3 對齊**：
   - 到了 P2.5 / P3，誠實 VC 比 LB 高 0.026–0.071。
   - 每一步的 LB 改善（−0.020 到 −0.037）是 View C 改善的 3–16 倍。
   - 不論紀錄值或 `inner`，View C 的**方向**都對（三步都改善），但**幅度**被嚴重壓縮。
   - 合理解釋：P2.5 的週期重置特徵、Kalman 室溫遞迴、P3 的冷季對稱 heating，主要改善的是冷季（Q4 test），9 月看不出效果。
   - 因此上一份紀錄「誠實 VC ≈ LB」只在 Stage 3 這一點成立，不能當成通用的換算。
3. **View A 較能反映冷季方法的改善幅度**：
   - S3 → P2.5 的 VA 改善（`inner` −0.034）與 LB 改善（−0.037）相當。
   - 對 P2（冷季、低溫外推）這類實驗，應以 **`inner` View A 為主要指標，`inner` View C 作為不得退化的檢查**，再加上 Audit B 30–50°F 的 heating 偏差。
4. **P3 Wave 2（refresh fan）的增益是早停偏差造成的**。誠實重評下 Gate 2 退回 P2.5 fan，這與審查 F4「P4 fan 增益在巢狀驗證下消失」一致。
5. **P3 heating（EB_K150_tau40）在誠實早停下仍被選中**：Audit B 偏差 −20.5%，冷季對稱化的效果穩定。
6. **P3 室溫（Kalman v2 `kal_blend_p25ep`）的選擇不變**：VC indoor 0.93530，`inner` 下反而略好。

## 6. Kaggle 對照（追加）

提交前檢查：883,200 列、無缺值、室溫皆在 50–95°F、fan ≤ 30、沒有負值。

```bash
kaggle competitions submit -c ntu-115-1-ml-learning-tech-reg-game \
  -f submissions/lightgbm_p3_kalman_champion_inner_es.csv \
  -m "P3 champion, honest inner early stopping (ES_MODE=inner), commit f573a25"
```

| P3 版本 | VA WMAE | VC WMAE | Public LB |
|---|---|---|---|
| 紀錄值（在評分 fold 上早停） | 1.31593 | 1.63430 | 1.59451 |
| `inner`（誠實早停） | 1.33026 | 1.66590 | **1.60031**（Ref 59474683） |

1. 誠實版的 LB 比舊版差 +0.0058，與 Stage 3 那層的 +0.0051 幾乎相同。也就是說，從 Stage 3 到 P3 多出的差距只有約 0.0007；其中也包含 P3 fan 退回 P2.5 版的影響。
2. 換句話說，`inner` VC 比紀錄值差的 +0.032 裡，真正反映到 test 的只有約 0.006，其餘是舊 VC 的樂觀偏差。這與 Stage 3 的結論一致。
3. 舊方式以 9 月早停選到的樹數，對 test 仍略有幫助（兩層都約 0.005）。若最終提交要榨出這 0.005，可在設定決定後改用最近月份早停或固定樹數重訓，但不能再用它來評分。
4. P3 Wave 2 的 fan 被拒，對 LB 的影響至多約 0.001。「P3 refresh fan 在誠實早停下沒有可靠增益」的判斷與 LB 相符。

## 產出

- `results/honest_reeval/p25_p3_compare.json`：紀錄值、`val`、`inner` 三組的 P2.5 / P3 champion 分數、選擇結果，以及 test 差異。
- `submissions/lightgbm_p3_kalman_champion_inner_es.csv`：`inner` 版 P3 champion 的 test 預測。
  - id 順序與 `lightgbm_p3_kalman_champion.csv` 相同。
  - 原檔與紀錄的 npz 最大差 3.8e-6。
  - 不在 git 中，已提交 Kaggle（見第 6 節）。
- 重跑產物：
  - ws8 `/var/tmp/b13902103/reeval/val/{p25_work,p3_work,logs}`
  - ws10 `/var/tmp/b13902103/reeval/inner/{p25_work,p3_work,logs}`
  - Kalman 變體的副本另存在各 helper 節點的同一路徑。
  - ws10 `/var/tmp/b13902103/reeval/recorded` 是原紀錄 scratch 的副本（不含 pseudo 檔）。

## 限制與未完成

- **P4 未重評**（依使用者指示）。程式已接好 `ES_MODE`，`src/reeval_p25_p4.sh` 的 `gbdt / pytorch / p4ens` 階段可以直接使用。
- **挑選偏差（F4）仍在**：
  - P2.5 的 rollout 與 blend 挑選；
  - P3 的 λ、α、EB K/τ、fan mix 比例；
  - 以上仍是在同一份 OOF（VA + VC）上挑出來的。
- **`inner` holdout 是設計選擇**：
  - View C 用 8 月做內層早停，對 9 月的 fan residual 選到 1398 棵樹，表現更差，顯示月份間差異大。
  - 若改用其他 holdout（例如 8 月下半），結果可能不同。
- **VA_SM 不完全可比**：`inner` 的 fan 沿用 P2.5，沒有 VA_SM 專用的 OOF。
- **Stage 1 的固定樹數仍有間接選擇偏差**，沒有處理。
