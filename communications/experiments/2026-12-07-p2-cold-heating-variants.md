# P2 冷季暖氣外推變體（基於誠實版 P3，`ES_MODE=inner`）

- 日期：2026-12-07
- 分支：`exp/hvac-dag-p2`
- 程式：
  - [src/p3_kalman_symmetry_pseudo.py](../../src/p3_kalman_symmetry_pseudo.py)（`HEAT_VARIANTS`、`heat_variant_kwargs`、`make_hdh_resid_fn`、`build_cold_tail_split`、`run_sym_heat --heat-variant/--cold-view`）
  - [src/dag_p2_stage2.py](../../src/dag_p2_stage2.py)（`_eval_split_taes_flexible` 新增 `extra_params`、`resid_fn`）
  - [src/es_policy.py](../../src/es_policy.py)（`inner_hold_idx`）
  - [src/p2_heat_variants.sh](../../src/p2_heat_variants.sh)
- 結果：[results/p2_heat_variants/](../../results/p2_heat_variants/)（各變體 `sym_heat_summary.json`、`p3_champion_summary.json`、`compare.json`）
- 起點：誠實版 P3（[2026-12-07-honest-reeval-p25-p3.md](2026-12-07-honest-reeval-p25-p3.md)，`/var/tmp/b13902103/reeval/inner`，VA 1.33026／VC 1.66590，LB 1.60031）

## 1. 目的

依 P2 計畫，改善冷季暖氣與低溫外推。修改對象是 P3 sym_heat 的三個無住戶 ID 暖氣模型：
- `h07`：L1，col 0.7。
- `hlt`：`linear_tree` Huber，λ=50。
- `symcool`：`h07` 加上 `sym_cool_per_deg`。

修改後依原流程重跑後續步驟：EB 混合 → refresh_fan → build_teacher → assemble。判定標準：
- 主要：誠實 View A。
- 不退化檢查：View C。
- 冷尾外推視角。
- Audit B 30–50°F 暖氣差距（目前 −20%，目標是縮小）。

計畫中的第 4 組「fan `linear_tree`」本輪沒有做。誠實版 P3 的 refresh_fan 已退回 P2.5 fan，要做必須從 P2.5 層修改，見第 7 節。

## 2. 變體

| 變體 | 作用於 | 內容 |
|---|---|---|
| `base` | — | 不改，作為重現對照 |
| `dr` | h07、hlt、symcool | 依溫度密度比加權樣本：`_compute_temp_density_weights(train 室外溫度, test 室外溫度)`，權重截斷在 [0.3, 3.0]。內層早停時權重依 keep mask 取子集，eval set 不加權。 |
| `mono` | h07、symcool（hlt 不變，因為線性葉不搭配單調限制） | 加上單調限制，`monotone_constraints_method="advanced"`：<br>• −1：Outdoor／outdoor 平均、最小、最大、ewm 欄<br>• +1：HSP、`heat_delta*`、`hdh*`、`cold_hinge*`<br>• 其他欄：0<br>完整對照表見 `MONO_HEAT_SIGNS`。<br>LightGBM 不允許 `regression_l1` 搭配單調限制，所以這兩個模型的目標函數改為 `huber`（alpha=5，與暖氣 `linear_tree` 相同），**本變體同時更換了目標函數**。 |
| `phys` | h07、hlt、symcool | 物理基底加殘差：<br>• 基底 `k_r·max(0, HSP − T_out)`；`k_r = Σheat / Σmax(0, HSP − T_out)`，只用該折 fit 列，按 8 氣候區分別估計，資料不足時退回全體值。<br>• 樹模型擬合 `y − 基底`，預測時加回基底。 |

其餘設定、EB 掃描（K、tau）與 Gate 1B 規則都與誠實版 P3 相同。

## 3. 冷尾外推視角（`--cold-view`，新增）

- 沿用 View A 的 5 折住戶切分，但只用 fit 列中室外 ≥25°F 的資料訓練，並在評分戶室外 <25°F 的列評分（共 6,876 列，其中 <20°F 有 3,213 列）。
- 內層早停的 holdout 是下一折室外 ≥25°F 的列，早停過程不會看到冷資料。
- 分別評估 L1（symcool 配置）、LT（hlt 配置）與兩者 50/50 平均，報告 MAE 與偏差（預測 − 真值）。

## 4. 執行

- 4 個變體各在一台節點上執行，共用誠實版 P3 已完成且與暖氣無關的部分（以 symlink 引用）：
  - s2、s3、p25。
  - `s1_heat_nohh_pure`。
  - Kalman v2 各變體與合併結果。
- 每個變體只重跑 sym_heat、refresh_fan、build_teacher 與 assemble（`--ignore-pseudo --no-export-submissions`）。

```bash
ES_MODE=inner NJ=48 src/p2_heat_variants.sh /var/tmp/b13902103/reeval/inner /var/tmp/b13902103/p2/<variant> <variant>
```

- 節點分配：base→ws10、dr→ws2、mono→ws4、phys→ws9。12:39 啟動，base、dr、phys 在 13:12–13:48 完成。
- mono 第一次執行因上述 L1 與單調限制的衝突失敗；改用 Huber 後於 13:49 重跑。
- 比較：

```bash
.venv/bin/python src/reeval_compare_p25_p3.py --run inner=... --run base=... ...
```

## 5. 結果

### 5.1 無 ID 暖氣基模型（VA / VA_SM / VC pooled MAE）

| 變體 | h07 | hlt | symcool |
|---|---|---|---|
| base | 2.28886 / 2.42903 / 0.08620 | 2.36008 / 2.50719 / 0.13864 | **2.21491** / **2.40799** / **0.08484** |
| dr | 2.28538 / 2.39048 / 0.08652 | 2.37553 / 2.49686 / 0.10958 | 2.26145 / 2.41257 / 0.08754 |
| mono | 2.41768 / 2.54039 / 0.15852 | 2.36077 / 2.50668 / 0.13864 | 2.41590 / 2.50644 / 0.16730 |
| phys | 2.33749 / 2.43075 / 0.09235 | 2.37639 / 2.51457 / 0.13206 | 2.34192 / 2.48716 / 0.09562 |

base 重現了誠實版 P3 的 sym_heat：h07 與 symcool 完全相同，hlt 差 +0.0003（多執行緒造成的非決定性）。

### 5.2 冷尾外推（<25°F MAE／偏差；<20°F MAE）

| 變體 | L1 | LT | 50/50 |
|---|---|---|---|
| base | 6.306 / −0.98；6.918 | 6.406 / −1.72；7.011 | **6.296** / −1.35；**6.897** |
| dr | 6.812 / −1.90；7.566 | 6.400 / −1.22；7.007 | 6.388 / −1.56；6.986 |
| mono | 6.980 / −1.55；7.774 | 6.407 / −1.72；7.013 | 6.618 / −1.63；7.276 |
| phys | 7.937 / −1.81；8.760 | **6.293 / −1.07；6.925** | 6.834 / −1.44；7.494 |

### 5.3 Gate 1B 勝出者與 P3 champion

| 變體 | Gate 1B | 最終 heat VA | heat VC | Audit B 30–50°F | test heating 平均 | **P3 VA WMAE** | **P3 VC WMAE** |
|---|---|---|---|---|---|---|---|
| 誠實版 P3 | EB_K150_tau40 | 2.11320 | 0.08520 | −20.47% | 1.9709 | 1.33026 | 1.66590 |
| base | EB_K150_tau40 | 2.11293 | 0.08520 | −20.46% | 1.9710 | 1.33021 | 1.66590 |
| dr | EB_K150_tau40 | 2.11430 | 0.08513 | −21.38% | 1.9534 | 1.33048 | 1.66588 |
| mono | EB_K150_tau40 | 2.12216 | 0.08615 | −17.66% | 2.0046 | 1.33205 | 1.66609 |
| phys | EB_K50_tau40 | **2.11144** | 0.08614 | −22.52% | 1.9332 | **1.32991** | 1.66609 |

三個目標（indoor、cooling、fan）在所有變體中都與誠實版 P3 相同：refresh_fan 都退回 P2.5 fan，Kalman 沿用。

最終 heating 在 View A 依室外溫度分段（MAE／偏差）：

| 變體 | <20°F | 20–25 | 25–35 | 35–50 | ≥50 |
|---|---|---|---|---|---|
| 誠實版 P3 | 6.483 / −2.29 | 5.576 / −1.44 | 4.428 / −0.73 | 3.291 / −1.36 | 0.846 / −0.54 |
| dr | 6.539 / −2.45 | 5.588 / −1.58 | 4.422 / −0.82 | 3.292 / −1.38 | 0.846 / −0.54 |
| phys | **6.397** / −2.30 | **5.521** / −1.41 | 4.420 / −0.69 | 3.300 / −1.39 | 0.846 / −0.55 |

## 6. 解讀

1. **沒有任何變體勝出。**
   - P3 WMAE 的差異都在 ±0.0004 以內，屬於雜訊。
   - phys 的 View A 稍好（−0.00035），但 View C 稍差，test heating 平均下降 0.038，Audit B 差距從 −20.5% 擴大到 −22.5%。
   - View A 每個溫度帶都已經是低估，降低 test 平均的方向應該是錯的。
   - 誠實版 P3 維持不變，不產生提交檔。
2. **無 ID 分支對最終結果的影響很小。**
   - 基模型的 VA 差異達 0.13–0.20，例如 mono 的 h07 +0.13；但經過 EB 混合後，最終差異只剩 0.002–0.009。
   - 最終暖氣主要由帶 ID 的 P2.5 暖氣決定。[Stage 1 住戶 ID 消融](2026-12-07-stage1-household-id-ablation.md)顯示 Q1／非 Q1 差距幾乎全部來自 ID。
   - 要縮小 Audit B，應調整 EB 權重或非 Q1 戶的分流，而不是再修改無 ID 分支的樹。
3. **phys 只對 `linear_tree` 有效。**
   - phys 的 LT 在 <25°F 是 6.29、偏差 −1.07，是所有組合中最好的外推。
   - 但 phys 的 L1 嚴重變差，L1 在 <25°F 從 6.31 變為 7.94。原因是 L1 樹對殘差無法外推，而基底與資料的關係又不完全線性。
   - 「L1 base + LT phys」的組合沒有測試。
4. **dr 對 L1 有害**（<25°F 從 6.31 變為 6.81），對 LT 略有幫助；這與 12-05 冷尾基準的結論一致：DR 只對室溫有用。
5. **mono 全面變差**，同時混入了目標函數改為 Huber 的效果。它是唯一讓 Audit B 縮小的變體（−17.7%，test heating 平均升至 2.0046），但 P3 VA 變差 +0.0018、VC 變差 +0.0002。

## 7. 限制與後續

- 只有一個種子；mono 同時改了兩件事（單調限制與目標函數）。
- fan `linear_tree`（計畫第 4 組）未做。
- 冷尾視角只用 ≥25°F 訓練，不等於 test 實際的外推情境：test 有 36,637 列 <20°F，且多數是非 Q1 戶。
- 建議下一步改為處理 EB 混合：依 Q1／非 Q1 分流，或依暖氣曝光量調整權重，而不是再修改無 ID 分支。
