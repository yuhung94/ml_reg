# 競賽報告 `competition_note.tex` / `competition_note.pdf` 撰寫紀錄

- **日期**：2026-12-11
- **目的**：依使用者指示，以最終選定的兩份提交檔 `p4_zero_thr_kal_lam015_w100.csv`（主選，Public LB `1.57172`）與 `p4_zero_thr.csv`（保險，Public LB `1.58116`）為主軸，參考 `note_example.pdf` 的六段式結構，撰寫高階易讀、不堆砌實作細節的競賽報告。
- **產出**：
  - [competition_note.tex](../../competition_note.tex)
  - [competition_note.pdf](../../competition_note.pdf)（7 頁，含 3 張 EDA／氣候分群佐證圖、以 `matplotlib` 重繪之三階段因果 DAG／跨家族融合架構圖，以及 Public LB 演進曲線圖）
  - [dag_ensemble_architecture.png](../figures/dag_ensemble_architecture.png)（由 `.venv/bin/python` 搭配 `matplotlib` 與 `Noto Sans CJK HK` 繪製，`300 dpi`）
- **資料來源與範圍**：依據 `communications/context.md`、`docs/dataset.md`、`communications/eda/2026-12-04-initial-eda.md`、`communications/eda/2026-12-04-household-regions-and-imputation.md`、`communications/experiments/2026-12-06-p4-cross-family-ensemble.md`、`communications/experiments/2026-12-10-postprocess-refit-av.md`、`communications/experiments/2026-12-11-indoor-probe-kalman-lambda.md` 與既有 EDA 圖檔（`01_panel_coverage.png`、`02_outdoor_temp_shift_ood.png`、`14_region_map_and_q1_coverage.png`）彙整，未重跑任何模型訓練或修改提交檔。
- **編譯與驗證**：使用 `PAPERSIZE=a4 xelatex`（`xeCJK` + `Noto Sans CJK HK`）連續編譯兩次產出 PDF，並以 `read_file` 逐頁檢視確認所有圖表與表格無重疊、無截斷或溢出。

## 2026-12-11 排版調整

- **目的與狀態**：完成圖片位置及大小調整，帳號改為 `b13902103_鄭宇宏`；其餘報告文字未修改。
- **範圍**：沿用既有 LaTeX、資料及圖檔，調整圖寬、浮動限制、章節分頁與字型；未重跑實驗或修改資料、特徵、模型、超參數或驗證方式。資料來源及限制同上。
- **編譯**：在專案根目錄以 `PAPERSIZE=a4 xelatex -interaction=nonstopmode -halt-on-error -output-directory=/tmp/ml-reg-note-layout /tmp/ml-reg-note-layout/competition_note.tex` 執行兩次；PDF 共 7 頁，無 overfull 警告；表格仍有 underfull 提示。以 `pdftoppm` 檢視頁面。
