#!/usr/bin/env bash
# P2 cold-season heating variants on top of a finished P3 work root (honest ES by default).
#
# Usage: [ES_MODE=inner] [NJ=48] src/p2_heat_variants.sh SRC_ROOT OUT_ROOT VARIANT
#   SRC_ROOT : finished re-evaluation root (s2_work, s3_work, p25_work, p3_work)
#   OUT_ROOT : new root for this variant; s2/s3/p25 and the heat-independent P3 pieces
#              (s1_heat_nohh, Kalman v2) are symlinked from SRC_ROOT, so only sym_heat and
#              what depends on it are recomputed
#   VARIANT  : base | dr | mono | phys (see HEAT_VARIANTS in src/p3_kalman_symmetry_pseudo.py)
# Steps: sym_heat --heat-variant VARIANT --cold-view -> refresh_fan -> build_teacher
#        -> assemble --ignore-pseudo --no-export-submissions
set -euo pipefail
export ES_MODE=${ES_MODE:-inner} OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SRC=$(realpath "$1"); OUT=$(realpath -m "$2"); VAR=$3
NJ=${NJ:-48}; export OMP_NUM_THREADS=$NJ
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY="$ROOT/.venv/bin/python"; P=src/p3_kalman_symmetry_pseudo.py
mkdir -p "$OUT/p3_work" "$OUT/logs"
for d in s2_work s3_work p25_work; do ln -sfn "$SRC/$d" "$OUT/$d"; done
for f in "$SRC"/p3_work/s1_heat_nohh_pure.* "$SRC"/p3_work/kal_var_* "$SRC"/p3_work/kalman_v2_preds.npz "$SRC"/p3_work/kalman_v2_ablation.json; do
  ln -sfn "$f" "$OUT/p3_work/$(basename "$f")"
done
for d in "$SRC"/p3_work/kal_boosters_*; do [ -e "$d" ] && ln -sfn "$d" "$OUT/p3_work/$(basename "$d")"; done
cd "$ROOT"
run() {
  local label=$1; shift
  echo "[$(date +%T)] $label start"
  if "$PY" $P "$@" --work-root "$OUT" --n-jobs "$NJ" > "$OUT/logs/$label.log" 2>&1; then echo "[$(date +%T)] $label done"
  else echo "[$(date +%T)] $label FAILED (see $OUT/logs/$label.log)"; exit 1; fi
}
run sym_heat --mode sym_heat --heat-variant "$VAR" --cold-view
run refresh_fan --mode refresh_fan
run build_teacher --mode build_teacher
run assemble --mode assemble --ignore-pseudo --no-export-submissions
echo "[$(date +%T)] P2 VARIANT $VAR ALL DONE ES_MODE=$ES_MODE"
