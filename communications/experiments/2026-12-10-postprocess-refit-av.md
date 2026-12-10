# 零值門檻後處理、全資料重訓代理實驗（中止）與 Adversarial Validation（2026-12-10）

## 目的

依使用者要求，嘗試兩類不需提交額度的常見 Kaggle 技巧：(1) 針對 MAE 的後處理（刻度對齊、零值門檻）；(2) 多 seed 平均與全資料重訓。第 (2) 項做到一半，使用者決定不再追求，改做 (3) adversarial validation，檢查 test 和 train 的差異，以及加權後的 CV 是否更接近 LB。

## 1. 後處理：刻度對齊與零值門檻

- 資料：P4 OOF `p4_ensemble_oof.npz`（agy scratch `p4_work`），其 `test_preds` 與 `submissions/p4_cross_family_ensemble_champion.csv` 完全相同（最大差 3.8e−6）。
- 觀察：train 的冷氣、暖氣、風扇目標 100% 落在 0.25 刻度上。P4 預測中，只有風扇已對齊刻度；暖氣只有 72.9% 在刻度上。室溫只有 63.6% 落在 0.5 刻度上，不是離散值。
- 掃描（ΔLB = 權重 × ΔMAE，負值代表改善）：
  - 四捨五入、無條件捨去、無條件進位到 0.25 刻度：冷氣與暖氣的效果在 1e−5～6e−4 之間，方向不一致；室溫四捨五入到 0.5 時變差 `+0.0016～+0.0031`。**不採用。**
  - 零值門檻（預測 < τ 改為 0）：三個視角都改善時，取最大的 τ，得到冷氣 1.5、暖氣 2.0、風扇 1.5。暖氣 τ=2.5～3 在 VA 更好，但 VA_SM 已開始變差；風扇 τ≥2.5 在 VC 變差。
  - 把接近 30 的風扇預測拉到 30：VC 變差，不採用。
- 原因：混合多個 L1 模型時，等於平均好幾個條件中位數。在多數模型預測 0（沒開）的列上，少數模型的正值會把平均拉成小的正數，在 MAE 下比直接預測 0 差。
- 結果（`.venv/bin/python src/postprocess_zero.py --oof`）：

  | 視角 | P4 | 加零值門檻 | Δ |
  | --- | ---: | ---: | ---: |
  | VA | 1.31169 | 1.30793 | −0.00376 |
  | VA_SM | 1.39711 | 1.39361 | −0.00351 |
  | VC | 1.61824 | 1.61601 | −0.00223 |

- 產出：`submissions/p4_zero_thr.csv`（冷氣改動 0.32%、暖氣 3.45%、風扇 9.05% 的列；暖氣平均 1.9734 → 1.9270）。程式：[src/postprocess_zero.py](../../src/postprocess_zero.py)。**尚未提交 LB。**
- 限制：門檻用同一份 OOF 選出，有輕微選擇偏差，但每個目標只有 1 個參數且曲線平滑。

## 2. 全資料重訓代理實驗（使用者要求中止）

- 動機：整條 pipeline 預測 test 時，都是平均 5 個 View A 折模型，而每個模型少用了 1/5 Q1 住戶的冬季資料。
- 設計（[src/refit_proxy.py](../../src/refit_proxy.py)）：對外層折 k，比較兩種做法：
  - `foldavg4`：4 個子模型的平均，每個子模型都再少一折的冬季資料，模擬目前預測 test 的方式。
  - `full`：用外層折 k 的全部訓練資料訓練，並加跑一個額外 seed。
  - 模型都用 P4 的 XGBoost 設定，樹數固定為 P4 各設定的 `iter_mean`（室溫 1645、暖氣有 ID 版 1496、暖氣無 ID 版 952）。
- 執行：ws3、ws8、ws9、ws10，各 32 threads。上游資料從 agy scratch rsync 到 `/var/tmp/b13902103/agy_scratch`。
- 部分結果（`results/refit_proxy/*.json`，已完成 12/15 折後中止）：

  | 設計 | 已完成折 | foldavg4 − full_s0（負值代表 full 較好） | full 雙 seed 平均 |
  | --- | --- | --- | --- |
  | 暖氣無 ID | 0–4 | −0.022、−0.029、+0.011、−0.019、−0.118（平均約 −0.035） | 和單一 seed 相差 ≤0.01 |
  | 暖氣有 ID | 0–3 | −0.007、−0.037、−0.013、−0.008 | 第 3 折 seed 間差 0.017 |
  | 室溫 | 0、2、4 | +0.009、−0.012、−0.018（full 變差） | seed 間差最多 0.038；foldavg4 比單一模型好約 0.01 |

  初步結論：暖氣用全資料重訓多半較好，室溫則是多模型平均較好，而且 seed 變異很大。使用者表示不在意這點表現，因此未整合進 pipeline。

## 3. Adversarial Validation

- 程式：[src/adversarial_validation.py](../../src/adversarial_validation.py)，在 ws9 執行：`OMP_NUM_THREADS=32 taskset -c 0-31 .venv/bin/python src/adversarial_validation.py --n-jobs 32`。
- 分類器：LightGBM 二元分類，label 1 為 test。設定 `n_estimators=400, lr=0.05, num_leaves=63, min_child_samples=200, subsample=0.5, colsample=0.8`，其餘沿用預設。CV 為 5 折 GroupKFold，以 `household_id` 分組。
- 特徵：只用兩個檔案都有的欄位，依住戶與時間排序後計算。
  - 天氣：`out`、`hum`、`out_d1`／`out_d4`（差分）、`out_r24_mean`／`min`／`max`、`out_r168_mean`、`hum_r24_mean`、`out−hsp`、`out−csp`。
  - 行為：`hsp`、`csp`、`deadband`、`hsp_d1`、`csp_d1`、24h 平均與標準差、`hsp_frac`（設定值非整數）、`sched`（Home／Sleep／Away／NA／custom）、`sched_change`、`hour_utc`。
  - 刻意排除日期、月份與 `household_id`。
- 結果（`results/adversarial_validation/summary.json`）：

  | 特徵集 | AUC | 主要特徵（gain 占比） |
  | --- | ---: | --- |
  | 全部 | 0.855 | `out_r168_mean` 0.21、`out_r24_min` 0.17、`hsp_r24_mean` 0.09、`csp_r24_mean` 0.09 |
  | 只用天氣（含 hour） | 0.906 | `out_r168_mean` 0.29、`out_r24_min` 0.25 |
  | 只用行為 | **0.523** | `csp_r24_mean`、`hsp_r24_mean`、`hsp_r24_std` |

  - Train 與 test 的差異幾乎全來自天氣，設定值與排程等使用行為的分佈幾乎相同（AUC 0.52）。
  - 「全部」的 AUC 比「只用天氣」低，可能是 `colsample` 稀釋了天氣特徵，不影響結論。
- 權重：`w = p/(1−p) · n_train/n_test`，裁切到 [0.01, 20]，有效樣本比例 15.7%。各月占權重比例：1 月 0.077、2 月 0.154、**3 月 0.243、4 月 0.194、5 月 0.151**、6 月 0.047、7 月 0.024、8 月 0.026、9 月 0.084。
- 依住戶群組與季節的權重分佈：

  | 列 | 權重占比 | 列數 | 住戶數 | 暖氣>0 比例 |
  | --- | ---: | ---: | ---: | ---: |
  | Q1 住戶 1–3 月（即 VA 評分列） | 0.473 | 144,384 | 66 | 0.275 |
  | Q1 住戶 4–5 月 | **0.284** | 193,248 | 66 | 0.082 |
  | 非 Q1 住戶 4–5 月 | 0.062 | 66,336 | 45 | 0.050 |
  | 非 Q1 住戶 6–9 月 | 0.083 | 524,736 | 134 | 0.002 |
  | Q1 住戶 6–9 月 | 0.099 | 386,496 | 66 | 0.007 |

- 加權 CV 與 LB 的一致性（[src/av_weighted_cv.py](../../src/av_weighted_cv.py)）。使用 6 個「OOF 的 test 預測與提交檔完全相同」的模型：s3_val 1.68806、s3_inner 1.69316、p25_val 1.65101、p3_val 1.59451、p3_inner 1.60031、p4 1.58583。

  | 視角 | Spearman ρ | Pearson r |
  | --- | ---: | ---: |
  | VA | 0.943 | 0.911 |
  | VA 加權 | 0.943 | 0.870 |
  | VC | 0.829 | 0.720 |
  | VC 加權 | 0.829 | 0.598 |
  | VA+VC | 0.943 | 0.806 |
  | VA+VC 加權 | 0.943 | 0.851 |

  用 AV 權重重新加權現有 OOF，並沒有讓 CV 更接近 LB。原因是 44% 的 test 相似權重落在沒有任何 OOF 的列上（主要是 Q1 住戶的 4–5 月）。只有 6 個點，排序比較的檢定力也很低。

## 結論

1. 零值門檻是可直接使用的小改善（OOF 約 −0.002～−0.004），候選檔 `submissions/p4_zero_thr.csv` 已備妥。
2. Q4 的分佈偏移本質上是天氣偏移，使用行為沒有變。冬季誤差應理解為「同樣的恆溫器行為遇到更冷的天氣」，可由天氣與物理外推來處理，不需要從 test 推測住戶行為。
3. 現有驗證視角沒有涵蓋最像 test 的 4–5 月與 2–3 月混合期。可考慮新增一個視角：對 VA 驗證住戶同時遮蔽並評分 1–5 月（等同把 VA_SM 的評分範圍擴大到 4–5 月），並以 AV 權重加權。尚未實作。
4. 134 戶中只有 45 戶有 4–5 月資料，其餘 89 戶在 train 中幾乎沒有像 test 的列。這和 LB probe 要回答的問題一致。

## LB probe 設計的配套調整

為了讓修正能直接相加，暖氣 probe 改以 `p4_zero_thr.csv` 為基準，[src/lb_probe.py](../../src/lb_probe.py) 的 `HEAT_ON_ZERO=True`。因此 probe 需要多一次提交來測 `p4_zero_thr` 本身的 LB（分數 key 為 `p4_zero_thr`）。室溫 probe 仍以 P4 為基準，因為兩個基準的室溫完全相同。合成測試在新基準下，預測與實際 ΔLB 相差 ≤0.004。
