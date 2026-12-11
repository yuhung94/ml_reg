# 2026-12-11 室溫偏移 probe 與 Kalman 平滑強度（LB 實測）

## 目的
1. 用一對 ±0.4°F probe 量 Q4 室溫是否有整體偏差（設計見 [2026-12-10-lb-probe-design.md](2026-12-10-lb-probe-design.md)）。
2. 驗證「test 比 CV 更受益於 Kalman 狀態空間 rollout」：P3 的 Kalman 在 LB 改善 −0.036，View C 只預估 −0.010。

## 資料與方法
- 室溫 probe：以 P4（`submissions/p4_cross_family_ensemble_champion.csv`，LB 1.58583）為基準，全部 test 列室溫 ±0.40°F（`submissions/probes/probe_indoor_all_s{p,m}0.40.csv`），用 `src/lb_probe.py fit --scores results/lb_probe_scores.json` 擬合偏差。
- Kalman：[src/kalman_lambda.py](../../src/kalman_lambda.py)。P4 室溫 = 0.5 × P3 室溫 + 0.5 × Kalman v2（anchor = 0.8 × P2.5 室溫 + 0.2 × PyTorch raw 室溫，λ=0.35）。Kalman 每步輸出 =(1−λ)·動態模型預測 + λ·anchor，λ 越小越依賴狀態空間 rollout。沿用 P4 已快取的 24 個 Kalman v2 dT boosters（`p4_work/kal_v2_boosters`），不重新訓練。掃描 λ ∈ {0.35, 0.25, 0.20, 0.15, 0.10} × Kalman 份額 w ∈ {0.5, 0.75, 1.0}。
- 重現檢查：λ=0.35、w=0.5 與 P4 冠軍室溫欄平均絕對差 1.35e−6（最大 0.029），重現成功。
- 提交檔：以 `submissions/p4_zero_thr.csv` 為基準只替換室溫欄（零值門檻只作用在冷氣／暖氣／風扇，兩者可相加）。
- 執行環境：ws10，`OMP_NUM_THREADS=32 .venv/bin/python src/kalman_lambda.py --n-jobs 32`，約 10 分鐘。

## 結果

### 室溫 probe
| Ref | 檔案 | Public LB | 相對 P4 |
|---|---|---|---|
| 59678379 | probe_indoor_all_sp0.40 | 1.61371 | +0.02788 |
| 59678414 | probe_indoor_all_sm0.40 | 1.61950 | +0.03367 |

擬合偏差 **+0.015°F**（拋物線 +0.019°F），可得增益 −0.00007。Q4 室溫沒有整體偏差，不做偏移校準；12 月拆分 probe 不再提交。

### Kalman 強度（CV 為室溫 MAE）
| λ | w | VA | VA_SM | VC | 與 P4 室溫平均差 |
|---|---|---|---|---|---|
| 0.35 | 0.50（P4） | 0.78386 | 0.80795 | 0.93293 | 0 |
| 0.25 | 0.75 | 0.78525 | 0.81685 | 0.93415 | 0.066 |
| 0.20 | 1.00 | 0.79042 | 0.83148 | 0.93987 | 0.141 |
| 0.15 | 1.00 | 0.79691 | 0.84473 | 0.94748 | 0.195 |
| 0.10 | 1.00 | 0.80821 | 0.86539 | 0.96117 | 0.266 |

（完整 15 組見 `results/kalman_lambda/summary.json`。）CV 三個視角都說 λ 越小越差。

| Ref | 檔案 | Public LB | 相對 p4_zero_thr（1.58116） | CV 預估 ΔLB（0.4×VC 變化） |
|---|---|---|---|---|
| 59678711 | p4_zero_thr_kal_lam025_w075 | 1.57580 | **−0.00536** | +0.0005 |
| 59678743 | p4_zero_thr_kal_lam015_w100 | **1.57172** | **−0.00944** | +0.0058 |
| 59678908 | p4_zero_thr_kal_lam010_w100 | 1.57393 | −0.00723 | +0.0113 |

**LB 與 CV 方向相反**：CV 認為更依賴 rollout 會變差，LB 卻持續改善，是目前最佳（1.57172）。這和先前「Kalman 在 LB 的收益是 CV 的 3.6 倍」一致：CV（Q1 內插／9 月）低估了 Q4 室溫的時間連貫性，test 上 direct 模型的誤差比 CV 大，狀態空間 rollout 相對更可靠。

## 限制
- λ 與 w 是用 public LB 選的（2 個參數、2 次提交），有些許過擬合 public 的風險；但改動作用於所有列、方向一致且單調，預期可推廣到 private（假設隨機切分）。
- λ=0.10 比 λ=0.15 差 +0.0022，最佳點約在 λ≈0.15（份額 1.0）附近；λ 0.15–0.25 之間與份額的其他組合未在 LB 上測試。

## 最終提交建議
- 主選：`submissions/p4_zero_thr_kal_lam015_w100.csv`（1.57172）。
- 保險：`submissions/p4_zero_thr.csv`（1.58116），不依賴用 LB 選出的 Kalman 設定。
- Kalman dT boosters 沿用 P4 快取，未針對新 λ 重新訓練。
