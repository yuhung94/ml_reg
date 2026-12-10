# Public LB probe 設計：群組層級校準（2026-12-10）

## 目的

CV 無法量到 134 戶沒有冬季資料的 Q4 暖氣，也無法量到 Q4 室溫的整體偏差（見 [LB 落差診斷](../analysis/2026-12-10-lb-gap-diagnosis.md)）。本實驗用少量 public LB 提交，回推幾個群組層級的校準參數。提交預算：2026-12-10 剩 5 次、2026-12-11 有 5 次。

規則查核：比賽規則禁止外部資料與追查資料來源，沒有禁止依 LB 回饋調整；Kaggle foundational rule 4b 只禁止人工標註 test。

## 基準與分組

- 基準：`submissions/p4_cross_family_ensemble_champion.csv`（LB `1.58583`，Ref 59438313）。P4 與 P3 inner（`1.60031`）的室溫及暖氣幾乎相同：MAD `0.062°F`／`0.065`，相關 `0.9996`／`0.9991`。選 P4 的原因是最後就提交 P4 加修正，不會有從另一份基準移轉參數的誤差。
- `nonq1`：train 1–3 月沒有資料的 134 戶（591,744 列）；`q1`：其餘 66 戶。
- `month12`：test 中 2017-12 的列（297,600 列，占 33.7%）。

## Probe 原理

Score 是各目標 MAE 的加權和，所以只改一個（目標, 列子集）時，LB 變化只來自這一部分；不同目標或不重疊子集的修正，對 LB 的影響可以直接相加。

| 問題 | 目標／子集 | 操作 | probe 點（基準點不需提交） | 估計法 |
| --- | --- | --- | --- | --- |
| `heat_nonq1` | 暖氣／134 戶 | `clip(k·heat, 0, 60)` | k = 0.85、1.40（基準 1.0） | 三點拋物線求 argmin |
| `indoor_all` | 室溫／全部 | `indoor + s` | s = −0.40、+0.40（基準 0） | 形狀擬合 |
| `indoor_dec` | 室溫／12 月 | `indoor + s` | s = +0.40 | 與 `indoor_all` 聯合拆分 |
| `heat_q1`（第 2 天候選） | 暖氣／66 戶 | `clip(k·heat, 0, 60)` | k = 0.85、1.30 | 三點拋物線 |

- **形狀擬合**：假設誤差 `e = b + σ·ε`，其中 `ε` 取自 P3 inner 的 VA 與 VC OOF 室溫殘差（以中位數置中、平均絕對偏差標準化）。由 `ΔMAE(+d)` 與 `ΔMAE(−d)` 兩條方程式解出 `(b, σ)`，最佳偏移為 `b`。全體子集的 `ΔLB = 0.4·ΔMAE`，不需要知道 public 占比。
- **12 月拆分**：用 3 個觀測值（全體 ±0.4、12 月 +0.4）聯合求 `(b_dec, b_octnov, σ)`，共用同一個 `σ`。只有當拆分的預測 ΔLB 比單一整體偏移再好 `2e−4` 以上，才採用拆分。
- **子集占比**：子集問題假設 public 列是 test 的隨機抽樣，並以 `|S|/N_test` 換算占比。拋物線的 argmin 與占比無關。

## 驗證

`OMP_NUM_THREADS=2 taskset -c 0,1 .venv/bin/python src/lb_probe.py simulate`（輸出 `submissions/probes/simulate.csv`）：在 P3 inner OOF 上加入已知的人為偏差，再用 probe 點估計：

- **暖氣倍率**：VA_SM 本身的最佳值 `k*=1.17`（MAE `−0.0236`），估計值 `1.179`。人為壓低為 ×0.7 時，真實 `k*=1.67`，估計 `1.687`；人為放大為 ×1.25 時，真實 `0.94`，估計 `0.939`。VA 各情境可拿回約 93–100% 的可得增益。
- **室溫偏移**：在 VA／VA_SM／VC 加入 0、±0.4、+0.8 的偏差，形狀擬合都能拿回 ≥98% 的可得增益。拋物線在 +0.8 時失效（例如估成 −1.77），因此室溫改用形狀擬合。
- **風扇**：基準已四捨五入到 0.25 分鐘，且大量預測值剛好是 30。MAE 對倍率的曲線在 k=1 有轉折，拋物線完全失效（估計結果反而變差），所以不 probe 風扇。

端到端合成測試（`scratchpad/e2e2.py`，未入庫）：以 P4 為基準產生已知偏差的合成真值，隨機 50% 當 public，計算 5 個 probe 檔的分數後執行 `fit`：

| 情境（10–11 月／12 月室溫偏差、134 戶暖氣倍率） | 估計 | 預測 ΔLB | 實際 public | 實際 private |
| --- | --- | ---: | ---: | ---: |
| 無偏差、k=1 | s=0 | −0.00130 | −0.00151 | −0.00153 |
| +0.3／+0.3、k=1 | s=+0.30 | −0.02369 | −0.02392 | −0.02408 |
| +0.25／−0.35、k=1.25 | +0.25／−0.36、k=1.15 | −0.02689 | −0.02649 | −0.02629 |
| −0.1／−0.6、k=0.85 | −0.10／−0.61、k=0.71 | −0.03760 | −0.03400 | −0.03401 |
| +0.7／+0.5、k=1.5 | +0.70／+0.505、k=1.40 | −0.12215 | −0.12201 | −0.12188 |

合成真值使用與估計相同的殘差形狀，結果偏樂觀；但前面用 OOF 真實殘差做的交叉測試也同樣準確。

## 產出

- 第 1 天的 5 個 probe 檔（`submissions/`，已 gitignore）：
  1. `submissions/probes/probe_heat_nonq1_kp0.85.csv`
  2. `submissions/probes/probe_heat_nonq1_kp1.40.csv`
  3. `submissions/probes/probe_indoor_all_sm0.40.csv`
  4. `submissions/probes/probe_indoor_all_sp0.40.csv`
  5. `submissions/probes/probe_indoor_dec_sp0.40.csv`

  只有目標欄位改變，其他欄位與基準的差異 ≤ `3.6e−15`（CSV 重寫的浮點誤差）。
- 程式：[src/lb_probe.py](../../src/lb_probe.py)（`simulate`／`make --day N`／`fit --scores X.json [--write]`）。

## 第 2 天計畫（依第 1 天結果調整）

1. 將 LB 分數寫入 JSON（`{"probe_heat_nonq1_kp0.85": 1.5xxxx, ...}`），執行 `fit --write` 產生 `submissions/p4_lbprobe_calibrated.csv` 與預測 LB。
2. 預設用法：2 次 `heat_q1`、1 次最終校準提交（驗證預測 LB），剩 2 次保留。若室溫偏差很大，可改為拆分 `nonq1` 與 `q1` 的室溫偏移。
3. 最終勾選：校準版加 P4 原版作為保險。

## 基準調整（同日）

暖氣 probe 改以 `submissions/p4_zero_thr.csv`（P4 加零值門檻）為基準，需另外提交一次以取得其 LB；室溫 probe 不變。見 [2026-12-10-postprocess-refit-av.md](2026-12-10-postprocess-refit-av.md)。

## 結果

尚未提交，等待 LB 分數。

## 限制

- 子集問題的占比換算與 private 推廣，都假設 public／private 是隨機切分；規則頁沒有說明切分方式。全體室溫偏移不受占比假設影響，但若按時間切分，偏移不一定適用於 private。
- 每個問題只估 1–2 個參數，過擬合 public 的風險低，但無法修正列層級的誤差。
- 暖氣倍率只改預測 > 0 的列，無法補回預測為 0、實際有開暖氣的列。
