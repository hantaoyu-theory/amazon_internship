#!/bin/bash
# ============================================================================================
# 8B student / 14B teacher — base_xor (CD + OPCD). Config MATCHES the 8B/14B spine (coref/gold/base)
# EXACTLY: run_iclr_ministral.sh (STU=8b) with the SERVED 14B teacher (top-K forward-KL, m14b @ :8020),
# NPROC=6 on GPUs 0-5, 14B served on 6,7, OPD_GMEM=0.30, gen8 shards on 0-5. Same fixed constants
# (BARE_STMT=1 / 8192 / temp 0.7 / 8-sample / 400 steps save-50 / beta=0 / --no-gold-filter / LoRA
# q,k,v,o,gate,up,down). Launched by pivot_to_8b_xor.sh AFTER the 3B base_xor run + 14B server are up.
#   nohup bash overnight_8b_xor.sh >> logs/overnight_8b_xor.master.log 2>&1 &
# ============================================================================================
set -u
cd "$(dirname "$0")"
export OLMO_TEACHER_URL="${OLMO_TEACHER_URL:-http://0.0.0.0:8020}"
export OLMO_TEACHER_MODEL="${OLMO_TEACHER_MODEL:-m14b}"      # served-model-name
export ICLR_TEACHERS=14b ICLR_METHODS="sft opd"
export OPD_GMEM="${OPD_GMEM:-0.30}"
export NPROC=6 TRAIN_GPUS=0,1,2,3,4,5 EVAL_GPUS=0,1,2,3,4,5  # 6,7 serve the 14B teacher
ts(){ date +'%Y-%m-%d %H:%M:%S'; }
echo "######## 8B/14B base_xor START $(ts) (served 14B, config-matched to spine) ########"
bash run_iclr_ministral.sh base_xor
echo "######## 8B/14B base_xor DONE $(ts) ########"
