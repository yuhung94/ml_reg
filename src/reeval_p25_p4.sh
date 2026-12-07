#!/usr/bin/env bash
# Re-run the P2.5 -> P3 -> P4 chain under a chosen early-stopping policy (src/es_policy.py)
# on top of a work root produced by src/reeval_stage23.sh (needs s2_work/ and s3_work/).
#
# Usage: ES_MODE={val|inner} src/reeval_p25_p4.sh WORK PHASE [ARGS...]
#   p25                 6 stage2_ep variants (parallel) -> 2 rollouts (parallel) -> stage3_fan_ep -> assemble
#   p3                  [4 Kalman v2 variants || s1_heat_nohh -> sym_heat] -> merge -> refresh_fan
#                       -> build_teacher -> assemble --ignore-pseudo
#   gbdt FAMILY TARGET  P4 CatBoost / XGBoost for one target (catboost|xgboost, TARGET or all)
#   pytorch             P4 PyTorch sequence model (recorded hyper-parameters = script defaults)
#   p4ens               P4 cross-family ensemble; CSV goes to WORK/p4_work/, never to submissions/
# Env: NJ (threads per process, default 24). No phase writes to submissions/.
set -euo pipefail
: "${ES_MODE:?set ES_MODE=val or inner}"
export ES_MODE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
WORK=$(realpath "$1"); PHASE=$2; shift 2
NJ=${NJ:-24}
export OMP_NUM_THREADS=$NJ
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY="$ROOT/.venv/bin/python"
LOG="$WORK/logs"; mkdir -p "$LOG"
cd "$ROOT"

run() {  # label, script, args...
  local label=$1; shift
  echo "[$(date +%T)] $label start"
  if "$PY" "$@" --work-root "$WORK" > "$LOG/$label.log" 2>&1; then
    echo "[$(date +%T)] $label done"
  else
    echo "[$(date +%T)] $label FAILED (see $LOG/$label.log)"; return 1
  fi
}
waitall() { local rc=0; for p in "$@"; do wait "$p" || rc=1; done; return $rc; }

case "$PHASE" in
  p25)
    P=src/p25_episode_trajectory.py; pids=()
    for v in p25_in_ep_col08 p25_in_ep_dr_med p25_cool_ep_col08 p25_cool_ep_col07 p25_heat_ep_col07 p25_heat_ep_lt_huber; do
      run "p25_$v" $P --mode stage2_ep --variant "$v" --n-jobs "$NJ" & pids+=($!)
    done
    waitall "${pids[@]}"
    # Recorded run: the rollouts ran on other nodes while stage3_fan_ep was running, so they
    # did not see p25_fan_ep_oof.npz (no fan anchor upgrade); keep that order.
    run p25_rollout_hard $P --mode rollout --reset-mode hard_ep_reset --n-jobs "$NJ" & a=$!
    run p25_rollout_float $P --mode rollout --reset-mode float_cont_ep_reset --n-jobs "$NJ" & b=$!
    waitall $a $b
    run p25_fan_ep $P --mode stage3_fan_ep --n-jobs "$NJ"
    run p25_assemble $P --mode assemble --no-export-submissions --n-jobs "$NJ"
    ;;
  p3)
    P=src/p3_kalman_symmetry_pseudo.py; pids=()
    for v in kal_v1_repro kal_v2_nohh kal_v2_p25ep kal_v2_p25ep_nohh; do
      run "p3_kal_$v" $P --mode kalman_v2 --kalman-variant "$v" --n-jobs "$NJ" & pids+=($!)
    done
    ( run p3_s1_heat_nohh $P --mode s1_heat_nohh --n-jobs "$NJ" && run p3_sym_heat $P --mode sym_heat --n-jobs "$NJ" ) & pids+=($!)
    waitall "${pids[@]}"
    run p3_kal_merge $P --mode kalman_v2 --kalman-variant merge --n-jobs "$NJ"
    run p3_refresh_fan $P --mode refresh_fan --n-jobs "$NJ"
    run p3_build_teacher $P --mode build_teacher --n-jobs "$NJ"
    run p3_assemble $P --mode assemble --ignore-pseudo --no-export-submissions --n-jobs "$NJ"
    ;;
  # Distributed P3 (src/reeval_p3_dist.sh): same steps as `p3`, split into pieces.
  p3kal)  # one Kalman v2 variant
    run "p3_kal_$1" src/p3_kalman_symmetry_pseudo.py --mode kalman_v2 --kalman-variant "$1" --n-jobs "$NJ"
    ;;
  p3sym)
    P=src/p3_kalman_symmetry_pseudo.py
    run p3_s1_heat_nohh $P --mode s1_heat_nohh --n-jobs "$NJ"
    run p3_sym_heat $P --mode sym_heat --n-jobs "$NJ"
    ;;
  p3rest)  # needs all kal_var_* files and kal_boosters_* dirs in WORK/p3_work
    P=src/p3_kalman_symmetry_pseudo.py
    run p3_kal_merge $P --mode kalman_v2 --kalman-variant merge --n-jobs "$NJ"
    run p3_refresh_fan $P --mode refresh_fan --n-jobs "$NJ"
    run p3_build_teacher $P --mode build_teacher --n-jobs "$NJ"
    run p3_assemble $P --mode assemble --ignore-pseudo --no-export-submissions --n-jobs "$NJ"
    ;;
  gbdt)
    fam=$1; tgt=$2
    run "p4_${fam}_${tgt}" src/p4_gbdt_models.py --family "$fam" --targets "$tgt" --n-jobs "$NJ"
    ;;
  pytorch)
    run p4_pytorch src/p4_pytorch_seq.py --epochs 10 --batch-size 128 --hidden 96 --stride 128 --lr 2.5e-3 --n-jobs "$NJ"
    ;;
  p4ens)
    run p4_ensemble src/p4_ensemble.py --out-csv "$WORK/p4_work/p4_cross_family_ensemble.csv" --n-jobs "$NJ"
    ;;
  *) echo "unknown phase $PHASE"; exit 2 ;;
esac
echo "[$(date +%T)] PHASE $PHASE ALL DONE ES_MODE=$ES_MODE"
