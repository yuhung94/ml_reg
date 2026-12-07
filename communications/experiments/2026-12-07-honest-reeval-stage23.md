# 實驗紀錄：Stage 2 / Stage 3 champion 的可重現組裝與誠實早停重評

- **日期**：2026-12-07
- **Git 分支**：`exp/hvac-dag-p2`
- **前置**：[程式碼審查](../analysis/2026-12-06-code-review-leakage-audit.md) F1（在評分 fold 上早停）、F7（champion 組裝程式缺失）；[誠實驗證紀錄](2026-12-06-honest-cv-lb-agreement.md)
- **程式**：
  - [src/assemble_champions.py](../../src/assemble_champions.py)
  - [src/es_policy.py](../../src/es_policy.py)
  - [src/reeval_stage23.sh](../../src/reeval_stage23.sh)
  - [src/reeval_compare.py](../../src/reeval_compare.py)
  - 修改 [src/dag_p2_stage2.py](../../src/dag_p2_stage2.py)、[src/dag_p2_stage3_fan.py](../../src/dag_p2_stage3_fan.py)
- **結果**：[results/honest_reeval/stage23_compare.json](../../results/honest_reeval/stage23_compare.json)

## 目的

1. 補上 `s2_champion_oof.npz`、`stage3_all4_champion_oof.npz` 的組裝程式（F7），讓 champion 可以從零件重建。
2. 用不看評分 fold 的早停重訓 Stage 2 / Stage 3 champion 的所有零件，量化 F1 在 champion 等級的樂觀偏差。這一層是 P2.5 → P3 → P4 的上游，Stage 3 Direct 有實測 LB 1.68806。

## 1. Champion 組裝（F7）

`assemble_champions.py` 依兩份 summary JSON 的 `composition` 組裝。

**Stage 2**
- indoor：`0.8·s2_in_col08_nohh_temp + 0.2·s2_daga_dr_med`
- cooling：`0.5·(s2_cool_col08_prob_hurdle + s2_cool_col07_prob_hurdle)`，乘上閘門 `1[p_cool_on ≥ 0.40]`
- heating：`0.5·(s2_heat_col07_nohh_hurdle + s2_heat_lt_huber_nohh)`，乘上閘門 `1[p_heat_nohh ≥ 0.35]`
- fan：佔位，取 `s2_daga_clean_col08` 第 3 欄
- Stage 1 機率的對齊：
  - VA：`s1_calib_v2_va_q1["q1_prob"]` 與 `s1_heat_prob_nohh_va_q1["q1_prob_nohh"]`
  - VC：`*_vc["train_prob" / "train_prob_nohh"][vc_idx]`
  - test：`test_prob_mean` 與 `test_prob_nohh_mean`
- 一律使用候選檔的 `va_oof`、`vc_oof`、`test_preds`（截斷後的值，不用 `test_raw`）。

**Stage 3（fan）**
- 先算 `f = 0.7·s3_resid_phys_withfeat_col07 + 0.3·s3_direct_s2_nophys`。
- 再依序套用：
  1. `p_sat30 ≥ 0.65` 時設為 30。
  2. `p_pos < 0.20` 時設為 0（兩者重疊時以 0 為準）。
  3. `round(f·4)/4`。
- 機率取自 `s3_direct_s2_withphys_col08_cls.npz`。
- 順序很重要：先套零閘門會讓部分列差 30。

**驗證**：對原始 scratch 產物重建，兩個 champion 的 `va_idx / vc_idx / va_oof / vc_oof / test_preds` 與原檔的最大絕對差都是 **0.0**。

## 2. 早停模式（F1）

`es_policy.py` 由環境變數 `ES_MODE` 控制：

| 模式 | 早停依據 | 之後 |
|---|---|---|
| `val`（預設，舊行為） | 被評分的驗證 fold | 直接使用早停的模型 |
| `inner` | 從 fit 列切出的內層 holdout | 用早停選到的樹數，在全部 fit 列上重訓 |

`inner` 模式的 holdout：
- 多 fold 視角（View A）：下一個 fold（(k+1) mod 5）的驗證列，也就是另一組住戶的 Q1。這些列本來就在 fold k 的 fit 列中。
- 單 fold 前向視角（View C）：fit 列中最後一個月（8 月）。

接入的位置：
- `dag_p2_stage2._eval_split_taes_flexible`：Stage 2 regressor。密度比樣本權重會跟著內層切分取子集；評估集維持不加權。
- `dag_p2_stage3_fan._eval_stage3_split`：Stage 3 direct / residual。
- `dag_p2_stage3_fan._fit_boundary_classifiers`：`p_pos` 與 `p_sat30` 分類器。

沒有改動的部分：
- Stage 1 本來就是固定樹數（900 / 400 / 375 / 350，分類器 300），沒有重跑，直接沿用原 scratch 的 6 個 `s1_*` 檔。不過這些固定樹數是依舊 TAES 的 View A 平均樹數設定的，有輕微間接洩漏，未處理。
- cooling 本來就固定 400 樹、不早停，所以兩種模式完全相同。
- `--hurdle-eval` 的 hurdle 配對沒有被任何 champion 使用，未接入，重跑時也不開。

## 3. 執行

- 候選參數依各候選 JSON payload 重建，見 `reeval_stage23.sh`。
- 只訓練 champion 會用到的目標欄：
  - `s2_daga_dr_med` 只跑 indoor
  - `s2_daga_clean_col08` 只跑 fan
  - 其餘依名稱只跑對應目標
- 各目標的模型彼此獨立，所以這樣做不影響結果。

```bash
# 原始 Stage 1 檔放在 /var/tmp/b13902103/reeval/s1
ES_MODE=inner src/reeval_stage23.sh /var/tmp/b13902103/reeval/inner /var/tmp/b13902103/reeval/s1 32 4   # ws10
ES_MODE=val   src/reeval_stage23.sh /var/tmp/b13902103/reeval/val   /var/tmp/b13902103/reeval/s1 24 4   # ws8，對照組
python src/reeval_compare.py --run recorded=<原 scratch> --run val=<val 根目錄> --run inner=<inner 根目錄> \
    --out results/honest_reeval/stage23_compare.json
```

- 環境：Python 3.12.16、lightgbm 4.6.0，ws8 與 ws10 各 144 cores。
- 耗時：每種模式約 60–65 分鐘，其中 `s2_daga_dr_med` 約占 30–50 分鐘。
- ws8 的 val 執行因 ssh 重試啟動了兩次，寫入同一個目錄。最終檔案的時間戳全部來自第二次完整執行（01:16–01:51），組裝也在最後一步才進行。程式碼與種子相同，所以結果不受影響。

## 4. 結果

### Champion（WMAE 與各目標 MAE）

| | VA indoor | VA cool | VA heat | VA fan | **VA WMAE** | VC indoor | VC cool | VC heat | VC fan | **VC WMAE** |
|---|---|---|---|---|---|---|---|---|---|---|
| 紀錄值 | 0.87358 | 0.43489 | 2.09546 | 2.50290 | **1.35608** | 0.97981 | 2.79005 | 0.08486 | 3.46081 | **1.65907** |
| 重跑 `val` | 0.87358 | 0.43489 | 2.09557 | 2.50851 | **1.35723** | 0.97981 | 2.79005 | 0.08486 | 3.46081 | **1.65907** |
| 重跑 `inner` | 0.88188 | 0.43489 | 2.14600 | 2.52836 | **1.37460** | 0.97831 | 2.79005 | 0.08567 | 3.61020 | **1.68851** |

- Kaggle public LB（紀錄值，Stage 3 Direct）：**1.68806**。
- `val` 重跑幾乎完全重現紀錄值：VC 完全相同；VA 只差 +0.0012，來自 linear-tree heat 與 Stage 3 direct fan 的微小不確定性。因此重建的指令是正確的。

### 零件（pooled MAE，VA / VC）

| 零件 | 紀錄值 | `val` | `inner` |
|---|---|---|---|
| s2_in_col08_nohh_temp | 0.88328 / 0.98171 | 同左 | 0.89398 / 0.97988 |
| s2_daga_dr_med | 0.88164 / 1.00867 | 同左 | 0.88553 / 1.00990 |
| s2_cool_col08 / col07 | 0.44347 / 2.83976；0.44694 / 2.84090 | 同左 | 同左（固定樹數） |
| s2_heat_col07_nohh_hurdle | 2.15613 / 0.08610 | 同左 | 2.23054 / 0.08703 |
| s2_heat_lt_huber_nohh | 2.22095 / 0.12850 | 2.22268 / 0.12850 | 2.26146 / 0.16081 |
| s2_daga_clean_col08（fan） | 2.88248 / 3.87672 | 同左 | 2.93221 / 3.87698 |
| s3_resid_phys_withfeat_col07 | 2.52901 / 3.60591 | 2.52851 / 3.60591 | 2.54942 / 3.69686 |
| s3_direct_s2_nophys | 2.67305 / 3.56482 | 2.69136 / 3.56482 | 2.73881 / 3.61465 |
| s3_direct_s2_withphys_col08 | 2.65181 / 3.83883 | 2.66210 / 3.83883 | 2.65853 / 3.87039 |

### Test 預測的改變（`inner` 減紀錄值，Stage 3 champion）

| | indoor | cool | heat | fan |
|---|---|---|---|---|
| 平均絕對差 | 0.045 | 0 | 0.038 | 0.099 |
| 平均差 | +0.028 | 0 | −0.023 | −0.033 |

## 5. 解讀

1. **Champion 等級的樂觀偏差已量化**：VA +0.0174（1.35608 → 1.37460），VC **+0.0294**（1.65907 → 1.68851）。
   - 主要來源是 VA heating（+0.051）與 VC fan（+0.149）。
   - VC fan 偏差大，是因為 Stage 3 residual 在 9 月早停只選到 1 樹，等於讓評分 fold 決定「不修正」。
2. **誠實的 VC（1.68851）幾乎等於實測 LB（1.68806）**，差距只有 0.0005；舊 VC 低估了 0.029。這是目前 CV 與 LB 對齊得最好的一次，支持「誠實早停 + View C」作為主要決策指標。
3. VC indoor 在 `inner` 下反而略好（−0.0015），表示以 8 月內層早停選到的樹數不比 9 月差。
4. Test 預測變化不大（indoor 平均 +0.03°F），所以 Stage 3 的 LB 預期變化有限。這題只能用 LB 確認。
5. Stage 3 的 blend 權重（0.7 / 0.3）與閘門（0.40 / 0.35 / 0.20 / 0.65）仍是在舊 OOF 上選的，選擇偏差（F4）尚未處理。

## 產出

- `results/honest_reeval/stage23_compare.json`：三組（紀錄值、`val`、`inner`）champion 與零件分數，以及 test 差異。
- `submissions/lightgbm_dag_p2_stage3_champion_direct_inner_es.csv`：`inner` 版 Stage 3 champion 的 test 預測。id 順序與原 `lightgbm_dag_p2_stage3_champion_direct.csv` 相同；原檔與紀錄的 npz 最大差 7e-15。這個檔案不在 git 中，已提交 Kaggle（見下節）。
- 重跑產物（約 350 MB × 2）：
  - 遠端：ws10 `/var/tmp/b13902103/reeval/inner`、ws8 `/var/tmp/b13902103/reeval/val`
  - 本機 session scratchpad 副本，非永久保存

## 6. Kaggle 對照（追加，2026-12-07）

提交前檢查：883,200 列、欄位與 id 順序與原 Stage 3 提交檔相同、無缺值；與原檔的平均絕對差 indoor 0.045、cool ~0、heat 0.038、fan 0.099。

```bash
kaggle competitions submit -c ntu-115-1-ml-learning-tech-reg-game \
  -f submissions/lightgbm_dag_p2_stage3_champion_direct_inner_es.csv \
  -m "Stage3 champion direct, honest inner early stopping (ES_MODE=inner), commit 03c66ff"
```

| 版本 | VA WMAE | VC WMAE | Public LB | VC − LB |
|---|---|---|---|---|
| 紀錄值（評分 fold 早停） | 1.35608 | 1.65907 | 1.68806 | −0.0290 |
| `inner`（誠實早停） | 1.37460 | 1.68851 | **1.69316**（Ref 59469774） | −0.0047 |

解讀：
1. 誠實早停版的 LB 比舊版差 +0.0051。CV 的方向正確（VA、VC 都變差），但 VC 的變化（+0.029）大部分是舊 VC 的樂觀偏差，真實的泛化損失只有約 0.005。
2. 誠實 VC 與 LB 的差距由 0.029 縮小到 0.0047，`inner` VC 可作為較可靠的絕對水準估計。
3. LB 略差的可能原因：以 8 月內層 holdout 選的樹數，對 test 期間不如以 9 月選的樹數合適（9 月時間上較接近、季節也較像）。也就是舊做法雖然讓 VC 分數樂觀，但選到的樹數本身對 test 略有幫助。
4. 因此後續 P2.5–P4 的重評應用 `inner` 的分數做**比較與決策**；最終提交時，可考慮在決定好設定後，以最近月份做早停或固定樹數重訓。這點尚未驗證。

## 限制與未完成

- 只重評到 Stage 3。P2.5、P3、P4 仍是舊早停加 OOF 選擇的結果。
  - P2.5 和 P3 的 `sym_heat`、`refresh_fan` 會呼叫本次已接入的 helper，所以設 `ES_MODE=inner` 就會生效。
  - P3 `_eval_split_taes_custom`（每 fold 自建特徵）、P4 CatBoost / XGBoost（`p4_gbdt_models._fit_one_fold`）、PyTorch 的 best-epoch 尚未接入。
  - P2.5 和 P3 有寫死的舊基準（`LOCKED_S3_*`、`LOCKED_P25_*`）會影響 gate 判斷。
  - 預設輸出路徑會覆蓋 champion 產物與提交檔。
- `inner` 的 holdout 是設計選擇。View C 的 8 月比 9 月更熱，heat 與 fan 的早停仍可能不穩。
- Stage 1 的固定樹數有間接選擇偏差，未處理。
