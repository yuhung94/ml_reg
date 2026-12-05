# Stage 3 `fan_energy` 下游物理殘差學習、雙峰邊界閘門與全四目標 Champion 實驗紀錄

- **日期**：2026-12-05
- **分支**：`exp/hvac-dag-p2`
- **狀態**：已完成（`stage3_all4_champion_oof.npz` 已鎖定並通過 Dual-View Gate 與 Audit B 檢驗；下一步接續 `P2.5` 週期重置軌跡／`P3` 跨家族融合）
- **核心程式**：[src/dag_p2_stage3_fan.py](../../src/dag_p2_stage3_fan.py)（銜接 [src/dag_p2_stage2.py](../../src/dag_p2_stage2.py) 鎖定之上游產出 `s2_champion_oof.npz` 與 [src/fan_equipment_analysis.py](../../src/fan_equipment_analysis.py) 之鼓風機設備物理公式）

---

## 0. 實驗設定與可重現資訊（依 AGENTS.md）

1. **實驗目的**：
   - 完成因果有序架構 **`DAG-A`（`Tin -> (cool, heat) -> fan`）** 之最後一哩 **Stage 3 (`fan_energy`)**；
   - 以 **Stage 2A/2B Champion**（`hat_indoor, hat_cool, hat_heat`）取代舊版 Stage 1 粗估並提取嚴格無洩漏之 **住戶風扇控制與冷暖連動參數公式 `fan_phys_hat`**；
   - 比較 **Direct 下游回歸（有無 `fan_phys` 欄位）**、**物理殘差學習（`fan - fan_phys_hat`）**、**二階段邊界分類器（`P(fan>0)` 與 `P(fan>=29.5)`）**、以及 **15 秒物理刻度（`0.25`-min rounding）** 在雙視角與 Audit B Test Q4 上之表現，並組裝鎖定全新全四目標 Champion。
2. **資料來源與範圍**：
   - 原始資料同 [2026-12-05-stage2-daga-and-p2-cold-extrap.md](2026-12-05-stage2-daga-and-p2-cold-extrap.md)：`data/raw/train.csv`（`1,315,200` 筆）與 `data/raw/test.csv`（`883,200` 筆）。
   - **上游 `(hat_indoor, hat_cool, hat_heat)` 對齊組合 (`_build_upstream_arrays`)**：
     - View A + Test Q4 訓練端：Q1（`144,384` 筆）取自 `s2_champion_oof["va_oof"][:, :3]`；Q2–Q3（`1,170,816` 筆）取自零洩漏 `s1_calib_v2_va_q23` 並套用相同 Bayes-L1 激活閘門（`s1_p_cool_on >= 0.40` 與 `s1_p_heat_nohh >= 0.35`）；Test Q4 取自 `s2_champion_oof["test_preds"][:, :3]`。
     - View C 訓練端（完全不觸碰 Test Q4）：Jan–Aug（`1,042,656` 筆）取自 `s1_calib_v2_vc` 套用相同 `0.40 / 0.35` 閘門；9 月評估列（`272,544` 筆）取自 `s2_champion_oof["vc_oof"][:, :3]`。
3. **前處理與特徵工程**：
   - **嚴格無洩漏 `fan_phys_hat` 參數抽取（`_build_leakfree_fan_phys`）**：
     - 參數包括關機基底 `glob_off` / `sched_off`（最小 20 筆，`Schedule` 分組）、製冷超前 `c_over` 與兩段比例 `c_2s_ratio`（`n>=10`）、鍋爐無風扇旗標 `h_zero`（`fan==0` > 70% 且 `n>=10`）與暖氣超前/延遲 `h_over`；
     - View A Q1 列僅用 `Q2–Q3` 抽取參數（零 Q1 接觸）；Q2–Q3 訓練列採 **Leave-One-Month-Out（剔除自身月 `m` 且不含 Q1）**；
     - View C 9 月列僅用 `Jan–Aug`（零 9 月接觸）；Jan–Aug 訓練列採 **2 個月 Leave-One-Block-Out（剔除同雙月區塊且不含 9 月）**；
     - Test Q4 同時計算全歷史訓練版 `fp_te_full`（包含 Q1 9 戶已知鍋爐 `h_zero` 指紋）與 `fp_te_q23`（僅 Q2–Q3 版，用於 Audit B 差異診斷）。
   - **Stage 3 衍生特徵（皆於連續 30 分鐘住戶段落內計算）**：
     - `base_v2` (62 維，無 `dayofyear`)
     - `CORE_S3_COLS` (14 維)：`hat_{indoor,cool,heat}`, `hat_{cool,heat}_cap30`, `hat_hvac_{sum,max,diff}`, `hat_in_minus_csp`, `hat_hsp_minus_in`, `hat_in_minus_out`, `hat_in_pos_db`, `s1_p_cool_on`, `s1_p_heat_nohh`
     - `TEMPORAL_S3_COLS` (9 維)：`hat_{cool,heat,hvac_max}_{lag1,lead1}`（捕捉跨 30m 窗格散熱延時與預熱）、`hat_hvac_sum_{2h,4h}`, `hat_indoor_diff_1h`
     - `PHYS_S3_COLS` (4 維，僅 `--include-phys-feats` 納入)：`fan_phys_hat`, `fan_phys_eq0 (<0.05)`, `fan_phys_ge295 (>=29.5)`, `fan_phys_minus_hvac_max`
4. **模型與超參數設定**：
   - LightGBM `4.6.0` `objective="regression_l1"`, `num_leaves=31`, `subsample=0.8`, `subsample_freq=1`, `force_col_wise=True`, `random_state=42`, `max_iter=2000`, `es_rounds=100`；Direct 組 `lr=0.05`、Residual 組 `lr=0.03`，對照 `colsample_bytree ∈ {0.8, 0.7}`；未設定參數沿用 LightGBM 4.6.0 預設；輸出強制截斷 `[0.0, 30.0]`。
   - **二階段邊界分類器（`--train-cls`）**：於 `89` 維（含 `PHYS_S3_COLS`）特徵上以 `LGBMClassifier(objective="binary", n_estimators=1000, lr=0.05, num_leaves=31, colsample=0.8, subsample=0.8, subsample_freq=1, early_stopping=50)` 訓練 OOF `P(fan > 0)` 與 `P(fan >= 29.5)`。
5. **驗證切分與評分方式**：
   - `region_load_viewA`（View A）＋ `sep_forward`（View C）雙視角加權 MAE，另對比套用 Stage 2B **Kalman Anchor (`λ=0.25`)** 後之 View C 成績與 Audit B Test Q4 `30–50°F` 差距。
6. **執行環境與指令**：
   - `ws1`–`ws6`（Dual Xeon 8352V, Python 3.12.16），`OMP_NUM_THREADS=72 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src`（因 `ws5` 負載曾升至 `134.0`，依規範取消並將 `s3_resid_phys_nofeat_col08` 轉派 `ws1` 在 `59s` 內完成）：
     - 驗證與物理消融：`.venv/bin/python src/dag_p2_stage3_fan.py --verify-only --s2-dir scratch/s2_work` 及 `--mode phys_check --out-dir scratch/s3_work`
     - 六組平行訓練：`.venv/bin/python src/dag_p2_stage3_fan.py --mode train_variant --name <exp> --s2-dir s2_work --out-dir s3_work ... --ch-thresh 1.0 --n-jobs 72`
7. **已知限制**：
   - Stage 3 L1 殘差模型因 `fan_phys_hat` 中位殘差為 `0.00` 而早停於 `1–51` 棵樹（僅微幅修補均值偏誤），真正大幅跨季修正由「與高樹數（`1,109` 樹）無物理依賴 Direct 模型融合 ＋ 雙峰邊界分類器」提供；且跨家族（CatBoost / XGBoost / 1D-CNN-GRU）融合與週期重置軌跡 (`P2.5`) 尚待後續執行。

---

## 1. 零訓練物理公式細部消融 (`s3_phys_check.json`)

| `use_hr4` (4h時段細分) | `smooth` (斜坡) | `ch_thresh` (開機門檻) | View A `fan_MAE` | View C `fan_MAE` | `VA + VC` | 四目標 WMAE (`VA / VC`) | Audit B `30–50°F` (`full / Q23`) |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| **`False`** | **`False`** | **`1.00`** | **`2.53462`** | `3.60075` | **`6.13537`** | **`1.36243 / 1.68706`** | `-13.60% / -14.35%` |
| `False` | `False` | `0.50` | `2.53655` | `3.59961` | `6.13616` | `1.36281 / 1.68683` | `-12.82% / -13.57%` |
| `False` | `False` | `0.00` | `2.53839` | `3.59917` | `6.13756` | `1.36318 / 1.68674` | `-12.63% / -13.38%` |
| `False` | `True` | `1.00` | `2.53709` | `3.60282` | `6.13991` | `1.36292 / 1.68747` | `-14.52% / -15.34%` |
| `True` | `False` | `1.00` | `2.56183` | **`3.58457`** | `6.14640` | `1.36787 / 1.68382` | `-12.72% / -13.03%` |

> **結論**：以 Stage 2 改良版 `(hat_cool, hat_heat)` 代入簡潔之 `use_hr4=False, smooth=False, ch_thresh=1.0`，**零訓練**即把 View A `fan_energy` 由 P1 `2.89353` 暴降至 **`2.53462`（`-0.35891`）**、View C 由 `3.66427` 降至 **`3.60075`（`-0.06352`）**；新增 4h 時段細分（`use_hr4=True`）會在暖季過擬合晝夜基底並使 View A 退步 `+0.027`，予以捨棄。

---

## 2. 六組 Stage 3 模型消融與物理欄位洩漏重演

| 實驗軌 (`es=100`) | 模式 | 特徵數 | View A `fan_MAE` (`fold iters`) | View C `fan_MAE` (`iters`) | 全四目標 WMAE (`VA / VC`) | Audit B `30–50°F` |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `s3_direct_s2_nophys` | Direct (不含 `fan_phys`) | `85` | `2.67305` (`[674,376,1320,629,495]`) | **`3.56482`** (`1109`) | `1.39011 /` **`1.67987`** | **`-1.91%`** (`5.85 / 5.74`) |
| `s3_direct_s2_withphys_col08` | Direct (含 `fan_phys`) | `89` | `2.65181` (`[191,246,382,366,291]`) | `3.83883` (`120`) | `1.38586 / 1.73467` | `+4.10%` (`5.88 / 6.12`) |
| **`s3_resid_phys_withfeat_col07`** | **Residual (`col=0.7`)** | `89` | **`2.52901`** (`[10,1,1,5,51]`) | `3.60591` (`1`) | **`1.36130`** `/ 1.68809` | `-12.31%` (`5.85 / 5.13`) |
| `s3_resid_phys_withfeat_col08` | Residual (`col=0.8`) | `89` | `2.52908` (`[1,1,1,22,41]`) | `3.60596` (`1`) | `1.36132 / 1.68810` | `-12.08%` (`5.85 / 5.13`) |
| `s3_resid_phys_nofeat_col07` | Residual (`nofeat, col=0.7`) | `85` | `2.53257` (`[26,2,1,1,2]`) | `3.61084` (`3`) | `1.36202 / 1.68907` | `-13.16%` |
| `s3_resid_phys_nofeat_col08` | Residual (`nofeat, col=0.8`) | `85` | `2.53293` (`[11,2,1,1,13]`) | `3.61344` (`1`) | `1.36209 / 1.68959` | `-13.11%` |

- **機制洞見**：將靜態住戶推估值 `fan_phys_hat` 放進 Direct GBDT 特徵 (`s3_direct_s2_withphys_col08`)，會在 LOMO/LOBO 內過擬合導致 View C 在第 `120` 棵樹過早早停崩潰（`3.83883`）；反觀剔除 `fan_phys` 欄位的 **`s3_direct_s2_nophys` 順暢訓練至 `1,109` 棵樹，拿下單模最佳 View C `3.56482`（`-0.09945` vs P1）**，與領先 View A 的物理殘差模型 **`s3_resid_phys_withfeat_col07`（`2.52901`）** 形成完美互補！

---

## 3. 融合、雙峰邊界分類器閘門與 `0.25m` 刻度量子化（Step 4）

- **二階段邊界分類器 OOF AUC (`s3_direct_s2_withphys_col08_cls.npz`)**：
  - 零值分類 `P(fan > 0)`：View A **`0.93304`**、View C **`0.92702`**。
  - 滿轉分類 `P(fan >= 29.5)`：View A **`0.97937`**、View C **`0.93162`**。
- **逐層疊加消融 (`rw7 = s3_resid_phys_withfeat_col07`, `dn = s3_direct_s2_nophys`)**：

| 階段／組合 | View A `fan_MAE` (`Δ vs P1`) | View C `fan_MAE` (`Δ vs P1`) | Audit B `30–50°F` |
| --- | ---: | ---: | --- |
| P1 基準 (`p1_calib_core_col07`) | `2.89353` | `3.66427` | `-7.2%` (`5.46 / 5.07`) |
| 零訓練 `fan_phys` | `2.53462 (-0.35891)` | `3.60075 (-0.06352)` | `-13.6%` (`5.87 / 5.08`) |
| 純 `0.70 * rw7 + 0.30 * dn` | `2.55257 (-0.34096)` | `3.57083 (-0.09344)` | `-9.2%` |
| ＋ 雙峰邊界閘門 (`p_pos<0.20→0, p_sat30>=0.65→30`) | `2.50628 (-0.38725)` | `3.46331 (-0.20096)` | `-9.2%` (`5.86 / 5.32`) |
| **＋ `0.25`-min 物理刻度四捨五入（鎖定 Champion）** | **`2.50290 (-0.39063)`** | **`3.46081 (-0.20346)`** | **`-9.21%` (`5.858 / 5.318`)** |

> 邊界分類器同時解決風扇「關機（`0`）」與「持續滿轉（`30`）」雙峰塌縮問題（View C 再降 `-0.1075`、View A 再降 `-0.0463`），而 `0.25`-min（15 秒）刻度對齊則於雙視角同步穩降 `-0.00338 / -0.00250`。

---

## 4. 全四目標歷史推進總表 (`exp/hvac-dag-p2` vs `master`)

| 版本階段 | `indoor_temp` (VA / VC) | `cooling` (VA / VC) | `heating` (VA / VC) | `fan_energy` (VA / VC) | **View A WMAE (`Δ vs v2`)** | **View C WMAE (`Δ vs v2`)** | 實測 / 備註 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| P0 鎖定底座 `v2_nodoy_reg` | `0.90616 / 1.00206` | `0.57124 / 3.13243` | `2.39086 / 0.08750` | `3.09851 / 3.66756` | `1.57458` (`—`) | `1.77832` (`—`) | **LB `1.84887`** |
| P1 舊並聯 `p1_calib_core_col07` | `0.90278 / 0.99711` | `0.51991 / 3.11480` | `2.30890 / 0.08692` | `2.89353 / 3.66427` | `1.50558` (`-0.06900`) | `1.77204` (`-0.00628`) | |
| Stage 1 路由 `routed_core_col08` | `0.89981 / 0.99596` | `0.56691 / 3.11102` | `2.32142 / 0.08648` | `3.09851 / 3.66756` | `1.55729` (`-0.01729`) | `1.77140` (`-0.00692`) | 全外生層雙勝 |
| Stage 2A/2B (`s2_champion` w/ P1 fan) | `0.87358 / 0.97981` | `0.43489 / 2.79005` | `2.09546 / 0.08486` | `(2.89353 / 3.66427)` | `1.43421` (`-0.14037`) | `1.69976` (`-0.07856`) | 上游三目標完成 |
| **Stage 3 All-4 Champion (Direct)** | **`0.87358 / 0.97981`** | **`0.43489 / 2.79005`** | **`2.09546 / 0.08486`** | **`2.50290 / 3.46081`** | **`1.35608 (-0.21850)`** | **`1.65907 (-0.11925)`** | **較 P1 `-0.14950 / -0.11297`** |
| **Stage 3 All-4 ＋ Kalman (`λ=0.25`)** | `0.87358 /` **`0.94918`** | **`0.43489 / 2.79005`** | **`2.09546 / 0.08486`** | **`2.50290 / 3.46081`** | **`1.35608 (-0.21850)`** | **`1.64682 (-0.13150)`** | **View C 較 P1 `-0.12522`** |

- **Test Q4 全區預測統計（`883,200` 筆）**：
  - 均值：`indoor=70.03986`、`cooling=0.64413`、`heating=1.57000`、`fan=5.16353`；極端 `<2°F` 均值：`indoor=67.6526`、`cooling=0.0`、`heating=7.7886`、`fan=9.4011`。
  - 物理邊界：`indoor ∈ [58.447, 84.149]`、`cooling ∈ [0.0, 48.214]`、`heating ∈ [0.0, 52.098]`、`fan ∈ [0.0, 30.0]`。
  - Audit B (`30–50°F`)：`indoor +0.43%`、`heating -43.74%`、`fan -9.21%`（`5.858 vs 5.318`）；Q4 全期 `fan` 差異 `-10.66%`。

---

## 5. 產出與後續路線 (Handoff to P2.5 / P3 / P4)

- **鎖定成品備份 (`scratch/s3_work/`)**：
  - [stage3_all4_champion_oof.npz](file:///home/student/13/b13902103/.gemini/antigravity-cli/brain/c08e91b7-b568-46ff-8aeb-1ec22067acc8/scratch/s3_work/stage3_all4_champion_oof.npz)（`va_idx`, `va_oof (144,384 × 4)`, `vc_idx`, `vc_oof (272,544 × 4)`, `test_preds (883,200 × 4)`）
  - [stage3_all4_champion_summary.json](file:///home/student/13/b13902103/.gemini/antigravity-cli/brain/c08e91b7-b568-46ff-8aeb-1ec22067acc8/scratch/s3_work/stage3_all4_champion_summary.json)
  - 六組消融報告與模型輸出 (`s3_*.json`, `s3_*_oof.npz`, `s3_direct_s2_withphys_col08_cls.npz`, `s3_phys_check.json`)。
- **後續步驟（依更新後 [future_plan.md](../future_plan.md)）**：
  1. **`P2.5` 週期重置型軌跡建模（Episode-Reset Rollout）** 與 **`P3` 跨家族融合（安裝 `catboost` / `xgboost` / `torch` 1D-CNN-GRU）**；
  2. 完成多家族融合與不確定度校準後，再啟動 **`P4` Curriculum Pseudo-Labeling** 彌補 134 無 Q1 戶冬季基線落差。
