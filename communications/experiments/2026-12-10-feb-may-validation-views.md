# 2–5 月驗證視角（D／E）：作為評分工具與作為 early stopping 來源（2026-12-10）

## 目的

Adversarial validation 顯示 2–5 月是 train 中最像 test 的期間（見 [2026-12-10-postprocess-refit-av.md](2026-12-10-postprocess-refit-av.md)）。依使用者提議，以 2–5 月切 validation，並直接在 validation 上做 early stopping（因為資料少，不再另切 inner holdout）。檢驗兩件事：(1) 用它評分時，排序是否更接近 LB；(2) 用它決定樹數再以全部資料重訓，交出的 LB 是否更好。

## 視角定義（[src/honest_cv.py](../../src/honest_cv.py) `build_views`）

- **D（時間切分）**：fit = 1 月與 6–9 月（928,848 列），val = 2–5 月（386,352 列，111 戶）。沒有任何住戶在 fit 中有同期目標值，和 test 相同；但 fit 的暖氣 >0 比例只有 1.2%（val 為 13.3%）。
- **E（住戶遮蔽）**：5 月以前已加入的 111 戶，依氣候區排序後輪流分成 5 折（每折 22–23 戶）。該折住戶的 1–5 月全部移出 fit，只評分其 2–5 月；其他住戶的 2–5 月留在 fit，因此有跨戶同期資訊。
- Early stopping 一律採 `val` 模式，也就是在評分折上早停。其餘沿用 honest_cv 的設定：LightGBM L1、`lr=0.05`、`num_leaves=31`，TAES 上限室溫／暖氣／風扇 2000 棵、patience 50，冷氣固定 400 棵；`*_reg` 設定加上 `col0.8/sub0.8`。

## 1. 作為評分工具（7 組有 LB 的特徵設定）

指令：`honest_cv.py run --config <cfg> --views D,E --modes val --out-dir results/honest_cv_de --n-jobs 32`，在 ws1／3／4／5／6／9／10 各跑一組。報表合併 `results/honest_cv` 與 `results/honest_cv_de` 後，以 `honest_cv.py report` 產生。

| 視角 | Spearman | Kendall | Pearson | nodoy − doy（LB = −0.05125） |
| --- | ---: | ---: | ---: | ---: |
| A_val | 0.750 | 0.619 | 0.957 | +0.01342 |
| C_val | 0.786 | 0.714 | 0.966 | +0.00995 |
| B_val | 0.643 | 0.429 | 0.962 | +0.02380 |
| **D_val** | 0.393 | 0.238 | 0.815 | **+0.05243** |
| **E_val** | 0.321 | 0.143 | 0.877 | **+0.06247** |

D、E 的排序一致性最差，對 `dayofyear` 方向的判斷錯得最嚴重；拿掉 `doy_cos` 時，D 顯示改善 −0.080，但 LB 實際變差 +0.008。可能原因：2–5 月夾在 fit 的 1 月與 6 月之間，日期與季節相位特徵在驗證時是內插；test 的 10–12 月則落在 9 月之後，需要外推。

## 2. 作為 early stopping 來源（實測 LB）

[src/es_view_submit.py](../../src/es_view_submit.py)：特徵設定 `v2_nodoy_reg`（原本 5 折平均的 LB 為 1.84887）。用全部 train 訓練每個目標一個模型，樹數取該視角各折 early stopping 樹數的平均；特徵、參數、seed（42）完全相同。在 ws6 執行：`es_view_submit.py --config v2_nodoy_reg --views A,D,E --n-jobs 32`。

| 提交（Ref） | 樹數（室溫／冷氣／暖氣／風扇） | Public LB |
| --- | --- | ---: |
| `esview_v2_nodoy_reg_A.csv`（59659608） | 858 / 400 / 343 / 461 | **1.84647** |
| `esview_v2_nodoy_reg_D.csv`（59659613） | 718 / 400 / 238 / 159 | 1.86374（+0.01727） |
| `esview_v2_nodoy_reg_E.csv`（59659621） | 540 / 400 / 128 / 216 | 1.86719（+0.02072） |

- D、E 都偏好較少的樹，但 test 反而需要更多樹。2–5 月資料最像 test 的天氣，卻無法代表「用全部資料訓練、再外推到 Q4」所需的模型容量。D 的 fit 缺少冬季資料，E 的驗證住戶在 fit 中只剩夏季資料，兩者都讓早停點偏早。
- 附帶結果：同一組特徵，用全部資料重訓單一模型（A 樹數）得到 1.84647，比原本 5 折平均的 1.84887 好 −0.0024。

## 結論

2–5 月視角不論作為評分工具或 early stopping 來源，都不如現行的 View A，不採用。Adversarial validation 找到的「最像 test 的期間」，在天氣分佈上像 test，但在任務結構上不像：test 是向後外推，D 是夾在中間的內插。

## 限制

- 只用一組特徵設定驗證 early stopping，且 3 份提交的差異只有 0.017–0.021。
- 未分解各目標各自的貢獻；冷氣三份都固定 400 棵。
- D／E 的評分使用 `val` 模式，結果有樂觀偏差；7 組的排序比較檢定力有限。
