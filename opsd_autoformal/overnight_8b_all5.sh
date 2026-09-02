#!/bin/bash
# ============================================================================================
# 8B student / 14B teacher — base_all5 (ALL FIVE instructions stacked: Unpars+XOR+∀drop+∀scope+Coref),
# CD ONLY. Config MATCHES the 8B/14B spine EXACTLY: run_iclr_ministral.sh (STU=8b) + SERVED 14B teacher
# (top-K forward-KL, m14b @ :8020), NPROC=6 on GPUs 0-5, 14B served on 6,7. Same fixed constants
# (BARE_STMT=1 / 8192 / temp 0.7 / 8-sample / 400 steps save-50 / beta=0 / --no-gold-filter / LoRA
# q,k,v,o,gate,up,down). CD only -> ICLR_METHODS="sft" (no OPCD, no rollout engine).
# TEST: does stacking all 5 single-fault instructions recover gold's value on multi-fault errors?
#   nohup bash overnight_8b_all5.sh >> logs/overnight_8b_all5.master.log 2>&1 &
# ============================================================================================
set -u
cd "$(dirname "$0")"
export OLMO_TEACHER_URL="${OLMO_TEACHER_URL:-http://0.0.0.0:8020}"
export OLMO_TEACHER_MODEL="${OLMO_TEACHER_MODEL:-m14b}"
export ICLR_TEACHERS=14b ICLR_METHODS="sft"      # CD ONLY
export NPROC=6 TRAIN_GPUS=0,1,2,3,4,5 EVAL_GPUS=0,1,2,3,4,5
ts(){ date +'%Y-%m-%d %H:%M:%S'; }
echo "######## 8B/14B base_all5 CD START $(ts) (served 14B, config-matched to spine) ########"
bash run_iclr_ministral.sh base_all5
echo "######## 8B/14B base_all5 CD DONE $(ts) ########"
