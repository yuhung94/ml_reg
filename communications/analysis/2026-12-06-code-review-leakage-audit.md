# 程式碼審查：資料洩漏、Bug 與 CV 樂觀偏差總體檢（P4 → baseline）

- **日期**：2026-12-06
- **Git 分支**：`exp/hvac-dag-p2`（唯讀審查，未修改任何 `src/` 程式）
- **目的**：使用者懷疑 LB 表現不如 CV 是因為 code bug 或 data leakage；依 `communications/` 紀錄由最新（P4）往回審查全部建模鏈。
- **範圍**：
  - P4：`src/p4_features.py`, `src/p4_gbdt_models.py`, `src/p4_pytorch_seq.py`, `src/p4_ensemble.py`
  - P3 / P2.5：`src/p3_kalman_symmetry_pseudo.py`, `src/p25_episode_trajectory.py`
  - Stage 1–3：`src/hvac_stage1_features.py`, `src/stage1_ablation.py`, `src/dag_p2_stage2.py`, `src/dag_p2_stage3_fan.py`
  - 基礎：`src/cv_eval.py`, `src/cv_stratified.py`, `src/compare_viewa_splits.py`, `src/fe_v2_experiment.py`, `src/fe_v3_experiment.py`, `src/p1_two_stage.py`, `src/baseline.py`, `src/hvac_features_experiment.py`
  - 未審：未追蹤的 `src/exp_a_*.py`, `src/exp_b_*.py`（尚未有紀錄）。
- **方法**：逐檔閱讀程式碼；載入 scratch 產物（`/home/student/13/b13902103/.gemini/antigravity-cli/brain/c08e91b7-b568-46ff-8aeb-1ec22067acc8/scratch/{s2_work,s3_work,p25_work,p3_work,p4_work}`）驗證索引對齊與分數重現；以小型 LightGBM 量測早停與切分設計的偏差。輔助腳本放在 session scratchpad（非永久保存）：`taes.py`（早停偏差）、`gap.py`（View A vs 前向切分）、`chk*.py`（資料／索引檢查）、`p4rev/`（P4 巢狀選擇重現）。環境：`.venv/bin/python`，2 cores。

## 結論摘要

1. **沒有發現硬性目標洩漏**：沒有任何驗證列的真實目標會流回它自己的預測。所有特徵（rolling/ewm/lag/lead、episode E1–E4、physics、fan_phys、住戶畫像）只用外生欄位與上游 OOF；Kalman／rollout 不使用真實室溫做觀測更新，初值只用 Aug 31 / Sep 30 23:30 的真值（合法）；`id` 從未進入特徵；提交檔 `id` 順序與 `sample_submission.csv` 一致，數值等於 `p4_ensemble_oof.npz["test_preds"]`。
2. **CV 與 LB 的落差主要是「量測方式偏樂觀」加上「季節外推本身就難」**，不是 bug。View A 1.31 對 LB 1.586 的落差大致來自：
   - 早停直接在評分 fold 上挑（全專案皆然），約 −0.02；
   - View A 的同日跨戶資訊，baseline 約 −0.03～−0.04（集中在室溫），越依賴日期／堆疊的模型越大；
   - 在同一份 OOF 上反覆挑權重、tau、gate；
   - VA_SM 實際上大部分沒有遮蔽；
   - 其餘主要是 Q4 季節外推的本質難度（134 戶沒有任何冬季目標）。
3. **View C 是較誠實的代理指標**（Stage 3 VC 1.659 ↔ LB 1.688），但 9 月幾乎沒有暖氣，對 Q4 最重要的 heating 沒有鑑別力。

## 發現（依嚴重度排序）

### F1. 早停在被評分的驗證 fold 上進行（TAES）——全面性、已驗證
- 位置：`cv_eval.py:147-156`、`fe_v2_experiment.py:200-209`、`fe_v3_experiment.py:216-226`、`p1_two_stage.py:133-142,558-571`、`stage1_ablation.py:183-193`、`dag_p2_stage2.py:984-995,1066-1100`、`dag_p2_stage3_fan.py:495-503,584-590`、`p3_kalman_symmetry_pseudo.py:1350-1362`、`p4_gbdt_models.py:102-108,142`、`p4_pytorch_seq.py:329-345`。
- 行為：`eval_set` 就是 OOF 要評分的列（View A 的 Q1，或 View C 的 9 月本身）。
- 量測（`taes.py`；3-fold View A 形式，lr 0.1，≤500 樹）：
  - 在評分 fold 上挑停點：WMAE 1.6360；
  - 改用其他 fold 的平均 best_iter：WMAE 1.6569；
  - **樂觀約 0.021**，主要來自 cool（0.581 vs 0.611）與 fan（3.121 vs 3.187）。
- 極端案例：
  - Stage 3 fan residual 停在 [1,1,4,8,49] 樹，VC 停在 1 樹；
  - VC heating 停在 29 樹；
  - CatBoost fan resid VA 停在 [2,5,20,5,1000]；
  - P1 有一個 heat fold 只有 63 樹。
- 對 test 的影響：沒有全資料重訓，test 是 5 個 fold 模型的平均，各自帶著在驗證 fold 上挑的樹數，因此會混入容量差異極大的模型（例如 63 樹的暖氣模型）。
- 修正方向：固定樹數，或從 fit 列切出內層 early-stopping 集。

### F2. View A 的切分設計會獎勵同日跨戶資訊——CV 設計問題、已驗證
- 位置：`cv_stratified.py:343-353`。
- 行為：驗證 = 驗證戶的 Q1；fit 包含其他 ~53 戶同一時段的 Q1 目標，以及驗證戶自己 Apr–Sep 的資料。test 期間則沒有任何戶有 Q4 目標。
- 證據：
  - 加入 `dayofyear` 讓 View A 變好，但 LB 反而 **+0.05**（1.900 vs 1.849），排序與 LB 相反；
  - `doy_cos` 仍留在所有 "nodoy" 版本中（`fe_v2_experiment.py:71`）。
- 量測（`gap.py`；同一個 150 樹 LightGBM）：

  | 評估列 | 切分方式 | WMAE | indoor |
  |---|---|---|---|
  | 9 月 | 留出住戶（View A 形式） | 1.9836 | 1.184 |
  | 9 月 | 前向（Jan–Aug → Sep） | 2.0009 | 1.261 |
  | Q1 | View A（3-fold） | 1.6878 | 1.130 |
  | Q1 | View B（Q2–Q3 → Q1） | 1.7148 | 1.181 |

- 效應：baseline 約 0.02–0.04；Kalman、堆疊這類更吃日期／跨戶訊號的模型，偏差推測更大（未量測）。

### F3. VA_SM 大部分沒有真的遮蔽——驗證 bug、已驗證
- 位置：`build_summer_masked_view_a_folds` 只在最後一層的 `fit_idx` 移除驗證戶的 Jan–May，上游輸入全部沿用 View A：
  - **cooling**：`p3_kalman_symmetry_pseudo.py:1818` 的 `up_vasm = up_va.copy()` 只替換 indoor 與 heat；`p4_gbdt_models.py:254-272` 中 `"gated_vasm_mae": va_sc` 直接沿用 VA 分數；P4 最終 VASM cooling 有 94.96% 的列與 VA 逐位元相同。因此 P3、P4 表上 `0.43148 / 0.43148` 一模一樣。
  - **fan**：`p3:1896,1902`、`p4_ensemble.py:646` 的 50% rollout 用 VA 版。
  - **indoor**：Kalman VASM 的 `direct_in` 用 P2.5 VA OOF（`p3:623,727,860`），P4 的 `p4_ensemble.py:470` 同樣如此。
  - **heating**：whh 分支用 VA 的 Stage 1 與 episode 特徵（`p3:1465`）；nohh 分支只換掉 heating 的 S1 欄。
- 真正遮蔽過的部分明顯變差：
  - fan s3_only：2.905 vs 2.505；
  - heating：2.284 vs 2.087；
  - Kalman λ=0.10：0.916 vs 0.806。
- 效應：VASM 1.399 偏樂觀，誠實值推估 ≥ ~1.45。Gate 1A 有 0.67 權重放在 VASM，而 λ 越大越偏向未遮蔽的 anchor，所以 λ 落在網格邊界 0.30。P3 紀錄中「LB 改善來自 VA_SM 對稱修復」的說法缺乏支持。

### F4. 在同一份 OOF 上反覆選擇（權重、tau、gate、λ、候選版本）——選擇偏差、部分已驗證
- P4 simplex：每次搜尋 1,771–3,003 組權重 × λ × tau，再在同一批列上回報分數；VC 只有單一 fold，等於完全 in-sample。
- 巢狀重現（4 個 VA fold 選權重、留出的 fold 評分）：
  - **fan**：巢狀 VA = 2.49139，P3 為 2.49077，in-sample 回報值為 2.48474。宣稱的 −0.006 變成 **+0.0006**，fold 權重在 [0,0,0,1]／[1,0,0,0] 之間跳動，**這個提升不成立**。
  - **cooling**：巢狀 VA 0.41893（in-sample 0.41871）；VC 以住戶對半切巢狀為 2.70301，仍明顯優於 P3 的 2.76229。**這個提升是真的**，很可能就是 P4 LB −0.0087 的來源。
  - **indoor**：約從 15k 組合中挑出，增益 −0.001～−0.004，與選擇雜訊同級（未量化）。
- P2.5／P3：每一層都從 7–30 個候選中挑選，各帶幾千分之幾的樂觀。另外 P3 Gate 3 規則是看過結果後才收緊的，目前程式（`p3:2542-2545`）會判 heating 不通過，但 `pseudo_gate_heating_energy.json` 寫的是 `passed_gate: True`，產物與程式不同步。
- 曲線大多平坦（gate τ 掃描約 ±0.002），單項影響小，但會累積。

### F5. 堆疊特徵的 train／test 分布不一致——輕～中度、部分已驗證
- **Test S1 是 5 fold 模型平均，CV 是單模型 OOF**（`dag_p2_stage2.py:415-417`）：平均後機率較平滑，硬閾值（cool ≥ 0.40、heat ≥ 0.35、episode hysteresis 0.20/0.10）會作用在校準不同的輸入上。
- **Fit 列的 Q2–Q3 S1 來自 leave-one-month-out**：沒有季節落差、比較準；test 則要外推到沒有人有目標的季節，所以 Stage 2 在 Q4 會過度信任 S1。
- **Kalman 全資料模型**：用 VC pipeline 特徵訓練（`p3:887-899`），卻套用在 VA pipeline 的 test 特徵上（`p3:747-756`）。`p25:2083-2084` 對 `2145-2146`、`p3:2822-2826` 也是同樣情況。
- **fan_phys 參數**：CV 用 Q2–Q3 擬合的參數（87 戶有暖氣接線參數），test 用全資料參數（98 戶）。`fp_te_full − fp_te_q23` 在 Q1 戶上平均差 0.120，hh172 差 2.58。
- **EB 權重 w = N/(N+150)**：VA 驗證列平均 0.41；test 的 Q1 戶平均 0.65（中位數 0.80）、非 Q1 戶中位數 0.007。K、τ 從來沒有在高 w 的區間驗證過。

### F6. 二階堆疊洩漏——輕微、推論
- 各階段的 fold map 一致（`build_all_hh_group5_folds` 沿用 View A 的 `hh_fold_map`），所以驗證列自身的上游值確實是 OOF。
- 但 fold k 的 fit 列中，其他 fold j 的 Q1 列的上游特徵來自 fold-j 模型，而 fold-j 模型訓練時看過 fold k 的驗證目標；整個專案沒有 nested CV。P1、Stage 2/3、P2.5 transition、Kalman、P4 都受影響，預期影響小。

### F7. 次要問題
- `p4_features.py:422`：`.groupby(seg).ffill().bfill()` 的 bfill 沒有分組，可能跨戶借值（只影響外生欄位，可忽略）。
- `_compute_s1_v2_derived`、`_build_s3_derived` 把 Sep 30 23:30 → Oct 1 視為連續，少數列的 lag 會跨越 Q23-LOMO S1 與 test S1（可忽略）。
- 分組依據用到 Q1 目標總和（`cv_stratified.py:303-327`，輕微）。
- **可重現性缺口**：repo 中沒有產生 `s2_champion_oof.npz`、`stage3_all4_champion_oof.npz` 的組裝程式；紀錄中的 `ml_reg_p4_in` 已不存在。這違反 AGENTS.md 的可重現要求。

## 已檢查無誤的項目
- 所有 rolling/ewm/lag/lead 特徵都在 train+test 串接後依 (household, timestamp) 排序計算，只用外生欄位；沒有缺口或重複；Sep 30 → Oct 1 連續。
- 住戶畫像、氣候區／MDS、`hh_peak_utc_hour`、`dr_med` 只用外生資料（含 test 外生資料，合法）。
- LOMO／q23 先驗：VA pool 為 Apr–Sep、VC pool 為 Apr–Aug，有 assert 排除 Q1 與 9 月；Stage 2/3 沒有使用。
- Episode E1–E4、`prev_float_*`：只用外生欄位加 S1 OOF，沒有真實 HVAC 狀態。
- P2.5 rollout 錨定在 Direct 預測，CV 與 test 一致，沒有用真值重錨；transition 模型與 Kalman dT 模型只用 fit 列訓練。
- PyTorch：標準化只 fit 在 fit 列；視窗、loss mask、stitching 與 `orig_preds[order]` 還原都正確；View C 只用 train 建表。
- 各階段 `va_idx`／`vc_idx` 完全一致；NaN 目標（1,936 列，四目標同時缺）全程有遮蔽；所有耗能目標 100% 落在 0.25 格點，四捨五入合理。
- 分數可從產物重現：P4 VA 1.31169 / VASM 1.39711 / VC 1.61824；Stage 2/3 champion 各目標數值。

## 建議
1. 改為固定樹數或內層 early-stopping 集，重新評估目前的 champion（量化 F1）。
2. 新增較誠實的驗證視角，例如 View B（Q2–Q3 → Q1），或在 View A 中移除其他戶與驗證日 ±N 天內的資料，與 View A 並列作為決策依據；移除 `doy_cos` 做消融（F2）。
3. 修正 VA_SM：上游 S1、P2.5 Direct、rollout、cooling 都要用遮蔽版重跑，否則停用這個指標（F3）。
4. 權重與 gate 選擇改用巢狀方式，或只接受跨 fold 穩定的變更；P4 的 fan 融合可以退回 P3（F4）。
5. 讓 test 的上游輸入與 CV 同源（例如 test S1 也改用與 OOF 一致的單模型或全資料重訓再校準），並統一 fan_phys 參數（F5）。
6. 把 champion 組裝程式加入 repo（F7）。

## 限制
- F1 的幅度是在 baseline 級模型上量測的；champion 等級沒有重訓量化。F2 在 Kalman／堆疊模型上的幅度未量測。indoor 的 P4 選擇偏差未量化。
- 未追蹤的 `exp_a_*`、`exp_b_*` 程式沒有審查。
