# 建模演進與技術報告（Modeling Trajectory & Technical Report）

**NTU 115-1 ML Learning Tech Regression Game** — **Rank 5**（Private LB **`1.59087`**，Public LB **`1.57172`**；相較初始 LightGBM Baseline **`2.15367`** 降低 **`-27.0%`**）。

> **快速導覽**：
>
> - 專案總覽與環境建置：[`README.md`](README.md)
> - 正式 7 頁競賽報告（PDF / LaTeX）：[`competition_note.pdf`](competition_note.pdf)／[`competition_note.tex`](competition_note.tex)
> - 最終提交 21 支核心模組對照：[`docs/pipeline.md`](docs/pipeline.md)
> - 完整實驗日誌索引：[`communications/context.md`](communications/context.md)

## 1. 問題診斷：跨季 OOD 與 67% 住戶冬季空白

本競賽要求使用 **2017 年 1–9 月（1,315,200 筆）** 資料，預測 **200 戶住宅** 於 **Q4（2017 年 10–12 月，883,200 筆）** 每 30 分鐘的四項 HVAC 指標，評分方式為加權平均絕對誤差（Weighted MAE）：

$$
\text{WMAE} = 0.4 \cdot \text{MAE}(\text{indoor\_temperature}) + 0.2 \cdot \text{MAE}(\text{cooling\_energy}) + 0.2 \cdot \text{MAE}(\text{heating\_energy}) + 0.2 \cdot \text{MAE}(\text{fan\_energy})
$$

透過完整探索性資料分析（[`communications/eda/eda_report.md`](communications/eda/eda_report.md)），我們確認了主導後續所有建模決策的三個結構性挑戰：

1. **住戶階梯式加入（67% 缺乏冬季資料）**：僅 **66/200 戶（33%）** 擁有 Q1 冬季紀錄；其餘 **134/200 戶（67%）** 直到 4–9 月才陸續加入（**45 戶**於 4–5 月、**89 戶**於 6–9 月）。
2. **嚴峻的低溫外推（Cold-Tail OOD）**：Test Q4 有 **24.3%** 的時間點低於該住戶整個訓練期間的最低室外溫度。若樹模型直接使用 `household_id`，會把只在夏天出現的住戶記成「從不開暖氣」，在冬季產生嚴重的低估偏差。
3. **目標物理特性分裂與零膨脹**：`indoor_temperature` 是高度平滑的熱狀態變數（`ACF(0.5h) = 0.988`），而 `cooling_energy`（`[0, 60]` 分鐘）、`heating_energy`（`[0, 60]` 分鐘）與 `fan_energy`（`[0, 30]` 分鐘、`0.25` 分鐘刻度）則是高度零膨脹的脈衝訊號，彼此受 HVAC 設備實體接線約束。

![8 氣候區分群與 Q1 冬季資料覆蓋率](communications/eda/figures/14_region_map_and_q1_coverage.png)

## 2. 多視角誠實驗證框架（Multi-View CV & Audit B）

單一驗證切分無法同時評估「無冬季紀錄住戶的跨季外推」與「未來月份的時間漂移」，因此我們建立了**多視角驗證 + 無監督診斷審計**框架（[`src/cv_eval.py`](src/cv_eval.py)、[`src/cv_stratified.py`](src/cv_stratified.py)、[`src/es_policy.py`](src/es_policy.py)）：

| 驗證視角                        | 建構方式                                                                    | 核心量測目標                                                                                                     |
| ------------------------------- | --------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| **View A（主視角）**      | 依 Test Q4 `Outdoor_Temperature` Ward 分群為 8 個氣候區，做分層 5-Fold CV | 評估全年泛化能力並穩定各折變異（5 折標準差由 `0.255` 降至 `0.144–0.172`）。所有最終主模型皆在此切分下訓練。 |
| **VA_SM（夏季遮蔽）**     | 評分時遮蔽驗證住戶的 1–5 月資料（`< 2017-06-01`）                        | 直接模擬 **89 戶 6–9 月才加入**、毫無冬季經驗的住戶在冷季的預測表現。                                     |
| **View C（時間切分）**    | 1–8 月訓練 $\to$ 9 月驗證                                                | 檢測時間非平穩性與單調時間特徵造成的過擬合。                                                                     |
| **Audit B（對稱性審計）** | 比對 Test Q4 `30–50°F` 區間內，Q1-66 戶與非 Q1-134 戶的平均暖氣預測差異 | 無監督 OOD 體檢；在提交前即揪出非 Q1 住戶暖氣被低估 **`-42.0%`** 的嚴重陷阱。                            |

**誠實早停（`ES_MODE=inner`）**：全鏈程式碼審計（[`communications/analysis/2026-12-06-code-review-leakage-audit.md`](communications/analysis/2026-12-06-code-review-leakage-audit.md)）確認專案無硬性目標洩漏，但發現在評分折上直接早停會造成約 `0.02–0.03` 的 CV 樂觀偏差。改採內層 holdout 早停並全訓練折重訓後，Stage 3 的誠實 View C（`1.68851`）幾乎完全對齊實測 Public LB（`1.68806`）（[`2026-12-07-honest-reeval-stage23.md`](communications/experiments/2026-12-07-honest-reeval-stage23.md)）。

## 3. 完整建模演進軌跡

從初始 Baseline 到 Rank 5 的每個主要里程碑，皆附有對應程式碼與實驗紀錄連結：

| 階段                                          |             Public LB | $\Delta$ LB | View A / View C CV                                  | 關鍵突破                                                                                                                                            | 程式碼與實驗紀錄                                                                                                                                                                                                                                                                                                                               |
| --------------------------------------------- | --------------------: | ------------: | --------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **0. Baseline**                         |           `2.15367` |            — | VC `1.9949`                                       | 原始特徵 + 9 月切分基礎 LightGBM                                                                                                                    | [`src/baseline.py`](src/baseline.py) · [紀錄](communications/experiments/2026-12-04-lightgbm-baseline.md)                                                                                                                                                                                                                                     |
| **1. HVAC 特徵 + 5-Fold**               |           `2.10320` |  `-0.05047` | —                                                  | Deadband、設定值階躍、滑動溫差與 5-Fold ES                                                                                                          | [`src/hvac_features_experiment.py`](src/hvac_features_experiment.py) · [紀錄](communications/experiments/2026-12-04-multiview-cv-benchmark.md)                                                                                                                                                                                                |
| **2. FE v2 + TAES + 8 氣候區**          |           `1.91667` |  `-0.18653` | VA `1.57775`                                      | 分目標早停（TAES）＋ 8 氣候區分層 5-Fold                                                                                                            | [`src/fe_v2_experiment.py`](src/fe_v2_experiment.py), [`src/cv_stratified.py`](src/cv_stratified.py) · [紀錄](communications/experiments/2026-12-05-viewa-stratified-split-comparison.md)                                                                                                                                                    |
| **3. 移除 `dayofyear`**               |           `1.84887` |  `-0.06780` | VA `1.57458`                                      | 剔除單調日期特徵（較 `v3_q4_doy_reg` `1.90012` 單步降 `-0.05125`），保留週期 `doy_cos`                                                      | [`src/fe_v3_experiment.py`](src/fe_v3_experiment.py) · [紀錄](communications/experiments/2026-12-05-fe-v3-ablation-and-taes.md)                                                                                                                                                                                                               |
| **4. Stage 1–3 物理因果 DAG**          |           `1.68806` |  `-0.16081` | VA `1.35608` / VC `1.65907`                     | 因果排序 `DAG-A`（排除 `s1_fan` 回饋）、`linear_tree + Huber` 冷尾外推、`fan_phys` 殘差＋雙峰閘門                                           | [`src/hvac_stage1_features.py`](src/hvac_stage1_features.py), [`src/dag_p2_stage2.py`](src/dag_p2_stage2.py), [`src/dag_p2_stage3_fan.py`](src/dag_p2_stage3_fan.py) · [Stage 2](communications/experiments/2026-12-05-stage2-daga-and-p2-cold-extrap.md) · [Stage 3](communications/experiments/2026-12-05-stage3-fan-physics-residual.md) |
| **5. P2.5 週期重置 + Kalman**           |           `1.61464` |  `-0.07342` | VA `1.32790` / VC `1.63682`                     | 35 項週期重置特徵（`Direct` `1.65101`）＋閉環 Kalman 室溫滾動（再降 `-0.03637`）                                                              | [`src/p25_episode_trajectory.py`](src/p25_episode_trajectory.py) · [紀錄](communications/experiments/2026-12-06-p25-episode-cycle-reset-trajectory.md)                                                                                                                                                                                        |
| **6. P3 對稱性 + EB + Kalman v2**       |           `1.59451` |  `-0.02013` | VA `1.31593` / VA_SM `1.39942` / VC `1.63430` | 76 欄無 ID 對稱暖氣（`nohh`）＋經驗貝氏縮減（`EB_K150_tau40`）將 Audit B 砍半（`-42.0% -> -21.3%`）＋ Kalman v2                               | [`src/p3_kalman_symmetry_pseudo.py`](src/p3_kalman_symmetry_pseudo.py) · [紀錄](communications/experiments/2026-12-06-p3-kalman-v2-symmetry-and-pseudo-gate.md)                                                                                                                                                                               |
| **7. P4 跨架構融合**                    |           `1.58583` |  `-0.00868` | VA `1.31169` / VA_SM `1.39711` / VC `1.61824` | 分目標融合 LightGBM、XGBoost、**SeqNet (1D-CNN + Bi-GRU, PyTorch)** 與重錨定 Kalman v2                                                        | [`src/p4_gbdt_models.py`](src/p4_gbdt_models.py), [`src/p4_pytorch_seq.py`](src/p4_pytorch_seq.py), [`src/p4_ensemble.py`](src/p4_ensemble.py) · [紀錄](communications/experiments/2026-12-06-p4-cross-family-ensemble.md)                                                                                                                  |
| **8. 後處理與 Kalman $\lambda$ 微調** | **`1.57172`** |  `-0.01411` | —                                                  | 零值門檻（`1.58116`，備選提交）＋室溫 Kalman $\lambda=0.15, w=1.0$（**主選 `1.57172`）** 取得**Private LB `1.59087`（Rank 5）** | [`src/postprocess_zero.py`](src/postprocess_zero.py), [`src/kalman_lambda.py`](src/kalman_lambda.py) · [零值門檻](communications/experiments/2026-12-10-postprocess-refit-av.md) · [Kalman $\lambda$](communications/experiments/2026-12-11-indoor-probe-kalman-lambda.md)                                                                 |

## 4. 四大核心方法突破

### 4.1 三階段物理因果 DAG（`DAG-A`）與嚴格排除 `s1_fan`

透過 4×4 Oracle 與無洩漏 OOF 成對依賴矩陣分析（[`communications/analysis/2026-12-05-target-dependency-dag-and-temporal-dynamics.md`](communications/analysis/2026-12-05-target-dependency-dag-and-temporal-dynamics.md)），我們證實符合實體因果順序的 **三階段 DAG（`DAG-A`，VA `1.51831` / VC `1.82354`）** 在雙視角皆嚴格優於全連接堆疊（`DAG-C`，VA `1.52552` / VC `1.83150`）：

- **Stage 1（外生物理底座）**：建立熱 RC 時間常數、太陽輻射、濕空氣熱力學與度日特徵，產生無洩漏 OOF 代理預測。
- **Stage 2（`indoor`、`cooling`、`heating`）**：`s1_indoor -> cooling` 顯著降低冷氣誤差（VA `-12.0%` / VC `-2.1%`），但 `s1_fan -> cooling` 反而讓 View C 惡化（`+1.4%`）。因此上游模型**嚴格排除 `s1_fan`**，避免雜訊反向污染。
- **Stage 3（`fan_energy`）**：將改良後的 Stage 2 `(cooling, heating)` 預測匯入下游風扇物理殘差模型。

![三階段物理因果 DAG 與跨架構融合總覽](communications/figures/dag_ensemble_architecture.png)

![4×4 成對有向依賴矩陣分析](communications/analysis/figures/12_pairwise_directed_dependency_matrix.png)

### 4.2 室溫預測：抗漂移雜訊 Lag 與 Kalman v2 狀態空間滾動

`indoor_temperature` 具有極高的時間連續性（`ACF(0.5h) = 0.988`，P1 殘差自相關達 `0.88–0.94`），單步直接預測容易產生鋸齒狀抖動；但傳統開環 AR 滾動雖然首步極準（`0.292°F`），在長達 92 天的 Q4 預測區間會累積嚴重漂移（`1.246°F`，劣於 Direct 的 `0.997°F`）。

我們透過 **Kalman v2 狀態空間更新** 同時兼顧平滑性與抗漂移：

1. 在訓練 $\Delta T$ 模型（`0.30 LGB(with_hh) + 0.70 LGB(nohh)`）時，對歷史室溫加入高斯雜訊 $\mathcal{N}(0, 0.5)$，迫使模型學會自我修正而非盲目複製前一步。
2. 每 30 分鐘將遞迴滾動狀態錨定回跨架構直接預測（`0.80 LGB(P2.5) + 0.20 SeqNet`）：

$$
\hat{T}_t = (1 - \lambda)\big(\hat{T}_{t-1} + \widehat{\Delta T}_t\big) + \lambda \cdot \hat{T}_t^{\text{direct}}
$$

實測掃描 $(\lambda, w)$ 顯示，提高時間平滑強度（$\lambda=0.15, w=1.0$）將 Public LB 推至 **`1.57172`**（較 `p4_zero_thr` 再降 `-0.00944`），而 $\lambda=0.10, w=1.0$ 更拿下最終最佳 **Private LB `1.59087`（Rank 5）**。

![AR 殘差滾動漂移與 Kalman 錨定對照](communications/analysis/figures/13_ar_residual_rollout_and_kalman_horizon.png)

### 4.3 暖氣冷尾外推與無 ID 對稱修復（`nohh` + EB 縮減）

在 Test Q4（`30–50°F`）區間，帶有 `household_id` 的模型對 134 戶非 Q1 住戶的暖氣預測比同氣候區 66 戶 Q1 住戶低了 **`-42.0%`**；此外，標準 L1 GBDT 在 `<25°F` 極寒區間因葉節點常數特性無法線性外推。

我們以三項針對性設計解決：

1. **76 欄無 ID 對稱管線（`nohh`）**：移除 `household_id` 與 10 個住戶指紋欄位，建立對稱冬季開關分類器（`P >= 0.40`，將 Audit B 偏差由 `-61.3%` 修正至幾乎完全對稱的 `0.4298` vs `0.4273`）與對稱暖氣回歸器。
2. **冷尾 `linear_tree + Huber` 外推**：以 50% L1 + 50% `linear_tree` Huber（`α=5, λ=50`）融合，將 `<25°F` 極寒區間暖氣 MAE 由 `6.630` 大幅壓低至 `5.226`（`<20°F`：`7.675 -> 5.719`）。
3. **經驗貝氏縮減（`EB_K150_tau40`）**：依每戶觀測到的冷天樣本數，平滑混合該戶專屬預測（`with_hh`）與群體對稱先驗（`nohh`），使 `VA_SM` 暖氣 MAE 下降 `-0.07842`、Audit B 偏差砍半（`-42.0% -> -21.3%`）。後續 LB Probe（對 134 戶暖氣乘以 `1.40` 實測 LB `1.59955`）也證實無殘餘低估空間（[`2026-12-10-lb-probe-design.md`](communications/experiments/2026-12-10-lb-probe-design.md)）。

![室外低溫分布與暖氣冷尾外推分析](communications/analysis/figures/03_outdoor_temp_and_cold_tail.png)

### 4.4 下游風扇物理殘差、雙峰閘門與跨架構融合（P4）

設備物理分析（[`communications/analysis/2026-12-05-fan-equipment-and-physics-analysis.md`](communications/analysis/2026-12-05-fan-equipment-and-physics-analysis.md)）證實 `fan_energy` 是 30 分鐘窗格內的鼓風機運轉分鐘數（上限 `30`、`0.25` 分鐘刻度），且在 **97.6%** 的冷氣啟動時段皆滿足 `fan >= min(cooling, 30)`（中位數延時 `+0.75` 分鐘）。

- **零訓練物理基準（`fan_phys`）**：僅將 Stage 2 的 `(cooling, heating)` 代入設備連動公式，零訓練即在 View A 擊敗 P1 GBDT 風扇模型（`2.894 -> 2.53462`）。
- **Stage 3 物理殘差 + 雙峰閘門**：模型專注學習 `fan_energy - fan_phys` 殘差，再搭配雙峰邊界分類器（`P(fan > 0) < 0.20 -> 0`、`P(fan >= 29.5) >= 0.65 -> 30`）與跨架構融合，將風扇誤差壓至 VA `2.48474` / VC `3.44992`。
- **分目標跨架構融合（P4）**：結合 **LightGBM**、**XGBoost** 與 **SeqNet (1D-CNN + Bi-GRU, PyTorch)**，在 `VA`、`VA_SM`、`VC` 三視角全面勝過 P3，Public LB 再降 `-0.00868`（`1.59451 -> 1.58583`）：

| 目標（權重）                 | 最終模型架構配比                                                                                                                     | 最終後處理                                                             |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------- |
| `indoor_temperature` (40%) | Direct `0.80 LGBM (P2.5) + 0.20 SeqNet` 錨定進 **Kalman v2** $\Delta T$（`0.30 with_hh + 0.70 nohh`）                    | 主選：$\lambda=0.15, w=1.0$（最佳 Private：$\lambda=0.10, w=1.0$） |
| `cooling_energy` (20%)     | `0.75 XGBoost + 0.25 SeqNet` ＋ LGBM 開關閘門（`P >= 0.45`）                                                                     | `< 1.5 -> 0`                                                         |
| `heating_energy` (20%)     | `1.00 LGBM`（`EB_K150_tau40` 融合 `with_hh` 與 `nohh`，50% L1 + 50% `linear_tree` Huber）＋ `nohh` 閘門（`P >= 0.40`） | `< 2.0 -> 0`                                                         |
| `fan_energy` (20%)         | `fan_phys` ＋ `0.25 LGBM + 0.25 XGBoost + 0.50 SeqNet` 殘差 ＋ 雙峰閘門（`<0.20 -> 0`, `>=0.65 -> 30`）                      | `< 1.5 -> 0`                                                         |

![風扇設備物理連動與冷暖耦合分析](communications/analysis/figures/07_fan_physics_and_cool_heat_coupling.png)

## 5. 走過的彎路與反面教訓（Tried & Rejected）

記錄被嚴格驗證並淘汰的假設，同樣是維持最終管線乾淨、避免過擬合的關鍵：

| 嘗試的方法                                        | 失敗原因與淘汰結論                                                                                                                                                                                | 實驗證據                                                                                                                                                          |
| ------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **單調 `dayofyear` 特徵**                 | **所有 CV 視角（A/B/C）與兩種早停模式全數誤判方向**（CV 顯示惡化 `+0.010 ~ +0.094`），但移除後實測 Public LB 大降 **`-0.05125`**。單調日期索引無法外推至 Q4，必須以規則明文禁止。 | [FE v3 紀錄](communications/experiments/2026-12-05-fe-v3-ablation-and-taes.md)、[誠實 CV 檢驗](communications/experiments/2026-12-06-honest-cv-lb-agreement.md)     |
| **上游加入 `s1_fan` 回饋（`DAG-C`）**   | 將 Stage 1 風扇預測回灌冷氣／暖氣使 View C 冷氣惡化（`+1.4%`），且違反設備物理因果順序。                                                                                                        | [DAG 依賴分析](communications/analysis/2026-12-05-target-dependency-dag-and-temporal-dynamics.md)                                                                  |
| **Stage 1 加入 LOMO 目標先驗**              | 傷害 Stage 1 風扇表現（`+0.074 ~ +0.213`）並惡化 Audit B（`-42.8% -> -48.2%`），故嚴格移至 Stage 3 使用。                                                                                     | [Stage 1 消融](communications/experiments/2026-12-05-stage1-hvac-physics-and-priors-ablation.md)                                                                   |
| **單家族 Pseudo-Labeling（Q4 / 冬季合成）** | 在 P3 Wave 3 遭門檻淘汰（`VA_SM` 暖氣惡化 `+0.05137`）；Stage 1 冬季合成資料亦傷害 Q1 住戶（`+0.05 ~ +0.33`），且效果僅止於已被 EB 涵蓋的 `nohh` 教師模型。                               | [P3 紀錄](communications/experiments/2026-12-06-p3-kalman-v2-symmetry-and-pseudo-gate.md)、[S1 合成冬季](communications/experiments/2026-12-07-s1-pseudo-winter.md) |
| **2–5 月驗證視角（View D / E）**           | 與實測 LB 的 Spearman 排序相關最低（`0.393 / 0.321`，遠低於 View A `0.750` / View C `0.786`），且選出的樹數偏少不利 Q4 外推（`1.86374` vs View A `1.84647`）。                          | [2–5 月視角實測](communications/experiments/2026-12-10-feb-may-validation-views.md)                                                                               |
| **最終 P4 套用 `0.25` 分鐘刻度四捨五入**  | 在 Stage 3 單家族風扇有效，但在 P4 跨架構融合與零值門檻後無額外增益，故最終後處理予以省略。                                                                                                       | [後處理紀錄](communications/experiments/2026-12-10-postprocess-refit-av.md)                                                                                        |
