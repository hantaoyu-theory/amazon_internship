#!/bin/bash
# ============================================================================================
# OVERNIGHT Ministral-3 run: the 4 priority cells (coref/gold x CD/OPCD) + base (Delta ref).
# 3B student / 8B teacher (Reasoning), CD=sft (off-policy soft-KL on 8B traces) + OPCD=opd
# (on-policy student rollout, 8B teacher scores). 8-GPU DeepSpeed train + 8-GPU sharded eval.
# Priority order: coref FIRST, then gold (the 4 cells), then base last. Each run_iclr_ministral.sh
# invocation loops ICLR_METHODS="sft opd" and is idempotent (done_cell skips ingested cells; RESUME
# skips already-trained ckpts) so a mid-run crash can be re-launched safely.
#   nohup bash overnight_ministral.sh > logs/overnight_ministral.master.log 2>&1 &
# ============================================================================================
set -u
cd "$(dirname "$0")"
export ICLR_TEACHERS=14b           # 8B student / 14B teacher (capable-student regime for the crossover)
export ICLR_METHODS="sft opd"      # CD then OPCD
# SERVED 14B teacher (top-K forward-KL, = the SAME beta=0 generalized_jsd_loss as OPSD; verified valid +
# fast: CD ~4.5s/step, OPCD ~9.5s/step w/ colocated 8B rollout engine). 14B serves on GPUs 6,7 (TP2, port
# 8020, --served-model-name m14b); the 8B student trains + evals on GPUs 0-5. Both CD and OPCD route through
# opsd_trainer L829 (external_teacher_url -> score_teacher_topk -> forward-KL over top-20). Consistent row.
export OLMO_TEACHER_URL="${OLMO_TEACHER_URL:-http://0.0.0.0:8020}"
export OLMO_TEACHER_MODEL="${OLMO_TEACHER_MODEL:-m14b}"    # must match the server's --served-model-name
export NPROC="${NPROC:-6}" TRAIN_GPUS="${TRAIN_GPUS:-0,1,2,3,4,5}" EVAL_GPUS="${EVAL_GPUS:-0,1,2,3,4,5}"
export OPD_GMEM="${OPD_GMEM:-0.30}"
mkdir -p logs
ts(){ date +'%Y-%m-%d %H:%M:%S'; }

echo "################################################################"
echo "# OVERNIGHT Ministral-3  start $(ts)"
echo "# cells: {base_coref, gold, base} x {sft(CD), opd(OPCD)}  8B teacher / 3B student"
echo "################################################################"

for PRIV in base_coref gold base; do   # 14B-teacher spine: gold/coref/base x CD+OPCD = 6 cells. (base_xor PIVOTED to the faster 3B/8B regime — see overnight_3b_xor.sh / pivot_to_3b_xor.sh.)
  echo; echo "======== [$PRIV] START $(ts) ========"
  bash run_iclr_ministral.sh "$PRIV"
  rc=$?
  echo "======== [$PRIV] EXIT rc=$rc $(ts) ========"
done

echo; echo "################ OVERNIGHT Ministral-3 COMPLETE $(ts) ################"
echo "=== per-privilege failure logs ==="
for f in logs/ministral3_*.failures; do [ -s "$f" ] && { echo "-- $f --"; cat "$f"; }; done
echo "=== registry cells ingested ==="
aws s3 ls s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/ministral3_proverqa_indomain/checkpoint/ --region eu-south-1 2>/dev/null | awk '{print $2}'
