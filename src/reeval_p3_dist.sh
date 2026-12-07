#!/usr/bin/env bash
# Run the P3 re-evaluation of one work root across several workstations.
# Started on the HOME node that holds WORK (s2_work, s3_work, p25_work already done).
#
# Usage: ES_MODE={val|inner} src/reeval_p3_dist.sh WORK HOST_V1 HOST_V2NOHH HOST_V2P25EP HOST_V2P25EPNOHH
#   Each HOST_* runs one Kalman v2 variant (kal_v1_repro, kal_v2_nohh, kal_v2_p25ep,
#   kal_v2_p25ep_nohh); a host equal to this node runs locally. Meanwhile this node runs
#   s1_heat_nohh -> sym_heat, then merges the variants and finishes P3 (refresh_fan,
#   build_teacher, assemble). Remote nodes get WORK copied to the same path (symlinks resolved).
# Env: NJ threads per process (default 48).
set -euo pipefail
: "${ES_MODE:?set ES_MODE=val or inner}"
WORK=$(realpath "$1"); shift
VARIANTS=(kal_v1_repro kal_v2_nohh kal_v2_p25ep kal_v2_p25ep_nohh)
HOSTS=("$@"); [ ${#HOSTS[@]} -eq 4 ] || { echo "need 4 hosts"; exit 2; }
NJ=${NJ:-48}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
ME=$(hostname -s)
DRV="$ROOT/src/reeval_p25_p4.sh"
cd "$ROOT"

pids=()
for i in 0 1 2 3; do
  v=${VARIANTS[$i]}; h=${HOSTS[$i]}
  if [ "$h" = "$ME" ]; then
    ES_MODE=$ES_MODE NJ=$NJ "$DRV" "$WORK" p3kal "$v" & pids+=($!)
  else
    (
      ssh "$h" "mkdir -p $WORK/p3_work"
      rsync -aL "$WORK/s2_work" "$WORK/s3_work" "$WORK/p25_work" "$h:$WORK/"
      rsync -a "$ROOT/src/" "$h:$ROOT/src/"
      ssh "$h" "cd $ROOT && ES_MODE=$ES_MODE NJ=$NJ src/reeval_p25_p4.sh $WORK p3kal $v"
      rsync -a "$h:$WORK/p3_work/kal_var_$v.npz" "$h:$WORK/p3_work/kal_var_$v.json" "$WORK/p3_work/"
      rsync -a "$h:$WORK/p3_work/kal_boosters_$v" "$WORK/p3_work/" 2>/dev/null || true
      rsync -a "$h:$WORK/logs/p3_kal_$v.log" "$WORK/logs/"
      echo "[$(date +%T)] $v from $h copied back"
    ) & pids+=($!)
  fi
done
ES_MODE=$ES_MODE NJ=$NJ "$DRV" "$WORK" p3sym & pids+=($!)
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
[ $rc -eq 0 ] || { echo "[$(date +%T)] a P3 piece FAILED"; exit 1; }
ES_MODE=$ES_MODE NJ=$NJ "$DRV" "$WORK" p3rest
echo "[$(date +%T)] P3 DIST ALL DONE ES_MODE=$ES_MODE"
