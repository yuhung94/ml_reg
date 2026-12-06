#!/usr/bin/env bash
# Retrain the Stage 2 / Stage 3 champion components under a chosen early-stopping
# policy and assemble the champions (see src/es_policy.py, src/assemble_champions.py).
#
# Usage: ES_MODE={val|inner} src/reeval_stage23.sh WORK_DIR S1_DIR [N_JOBS] [PAR]
#   WORK_DIR : output root; gets s2_work/ and s3_work/
#   S1_DIR   : holds the fixed-tree Stage 1 npz files (s1_calib_v2_*, s1_heat_prob_nohh_*)
#   N_JOBS   : LightGBM threads per run (default 36)
#   PAR      : Stage 2 runs in parallel (default 4)
# Flags per candidate are the ones recorded in each candidate's JSON payload.
set -euo pipefail
: "${ES_MODE:?set ES_MODE=val or inner}"
export ES_MODE
WORK=$(realpath -m "$1"); S1=$(realpath "$2"); NJ=${3:-36}; PAR=${4:-4}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY="$ROOT/.venv/bin/python"
S2="$WORK/s2_work"; S3="$WORK/s3_work"; LOG="$WORK/logs"
mkdir -p "$S2" "$S3" "$LOG"
for f in s1_calib_v2_va_q1 s1_calib_v2_va_q23 s1_calib_v2_vc s1_heat_prob_nohh_va_q1 s1_heat_prob_nohh_va_q23 s1_heat_prob_nohh_vc; do
  ln -sf "$S1/$f.npz" "$S2/$f.npz"
done
export OMP_NUM_THREADS=$NJ
cd "$ROOT"

S1ARGS="--s1-va-npz $S2/s1_calib_v2_va_q1.npz --s1-va-q23-npz $S2/s1_calib_v2_va_q23.npz --s1-vc-npz $S2/s1_calib_v2_vc.npz --s1-heat-nohh-dir $S2"
s2() {  # name, extra args...
  local name=$1; shift
  echo "[$(date +%T)] stage2 $name start"
  $PY src/dag_p2_stage2.py --mode stage2 --name "$name" --out-dir "$S2" --n-jobs "$NJ" $S1ARGS "$@" \
    > "$LOG/$name.log" 2>&1 && echo "[$(date +%T)] stage2 $name done" || { echo "stage2 $name FAILED"; return 1; }
}

# Stage 2 candidates (only the target columns the champion uses are trained).
pids=()
run_bg() { "$@" & pids+=($!); if [ ${#pids[@]} -ge "$PAR" ]; then wait "${pids[0]}"; pids=("${pids[@]:1}"); fi; }
run_bg s2 s2_daga_dr_med --s2-spec daga_clean --colsample 0.8 --dr-clip 0.3,3.0 --targets indoor_temperature
run_bg s2 s2_in_col08_nohh_temp --s2-spec daga_in_temp --prob-mode nohh_heat --colsample 0.8 --targets indoor_temperature
run_bg s2 s2_daga_clean_col08 --s2-spec daga_clean --colsample 0.8 --targets fan_energy
run_bg s2 s2_cool_col08_prob_hurdle --s2-spec daga_clean --prob-mode cool_only --colsample 0.8 --targets cooling_energy
run_bg s2 s2_cool_col07_prob_hurdle --s2-spec daga_clean --prob-mode cool_only --colsample 0.7 --targets cooling_energy
run_bg s2 s2_heat_col07_nohh_hurdle --s2-spec daga_clean --prob-mode nohh_heat --colsample 0.7 --targets heating_energy
run_bg s2 s2_heat_lt_huber_nohh --s2-spec daga_clean --prob-mode nohh_heat --colsample 0.7 --linear-tree --lt-objective huber --lt-lambda 50 --targets heating_energy
for p in "${pids[@]}"; do wait "$p"; done

# Stage 2 champion: Stage 3 reads s2_champion_oof.npz from its --s2-dir.
$PY src/assemble_champions.py --s1-dir "$S2" --s2-dir "$S2" --s3-dir "$S3" --out-dir "$S2" --stage2-only

s3() {
  local name=$1; shift
  echo "[$(date +%T)] stage3 $name start"
  $PY src/dag_p2_stage3_fan.py --mode train_variant --name "$name" --s2-dir "$S2" --out-dir "$S3" --n-jobs "$NJ" \
    --include-temporal --ch-thresh 1.0 --max-iter 2000 --es-rounds 100 "$@" \
    > "$LOG/$name.log" 2>&1 && echo "[$(date +%T)] stage3 $name done" || { echo "stage3 $name FAILED"; return 1; }
}
s3 s3_resid_phys_withfeat_col07 --target-mode residual --include-phys-feats --colsample 0.7 --lr 0.03 &
s3 s3_direct_s2_nophys --target-mode direct --colsample 0.8 --lr 0.05 &
s3 s3_direct_s2_withphys_col08 --target-mode direct --include-phys-feats --colsample 0.8 --lr 0.05 --train-cls &
wait

$PY src/assemble_champions.py --s1-dir "$S2" --s2-dir "$S2" --s3-dir "$S3" --out-dir "$S3"
echo "[$(date +%T)] ALL DONE ES_MODE=$ES_MODE"
