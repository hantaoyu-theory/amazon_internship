#!/bin/bash
# 3B student / 14B teacher — gold, coref, base. SERVED 14B (config-matched to the 8B/14B spine:
# run_iclr_ministral_3b14b.sh = same served runner, STU=3b). "CD first, then OPCD": loop method OUTER
# so all three CD cells finish before any OPCD cell. 14B served on GPUs 6,7; 3B trains/evals on 0-5.
set -u; cd "$(dirname "$0")"
export OLMO_TEACHER_URL="${OLMO_TEACHER_URL:-http://0.0.0.0:8020}" OLMO_TEACHER_MODEL="${OLMO_TEACHER_MODEL:-m14b}"
export OPD_GMEM="${OPD_GMEM:-0.30}" NPROC=6 TRAIN_GPUS=0,1,2,3,4,5 EVAL_GPUS=0,1,2,3,4,5
export ICLR_TEACHERS=14b
ts(){ date +'%Y-%m-%d %H:%M:%S'; }
echo "######## 3B/14B START $(ts) (served 14B, CD-first then OPCD) ########"
for M in sft opd; do
  for PRIV in gold base_coref base; do
    echo "==== [$PRIV / $M] $(ts) ===="
    ICLR_METHODS="$M" bash run_iclr_ministral_3b14b.sh "$PRIV"
  done
done
echo "######## 3B/14B DONE $(ts) ########"
