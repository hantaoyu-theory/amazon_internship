#!/bin/bash
# ============================================================================================
# 3B student / 8B teacher — base_xor (CD + OPCD), the instruction targeting Ministral's dominant
# XOR-drop error cause. COLOCATED 8B teacher (--teacher-model-path, NO served 14B), 8-way DDP on all
# GPUs. Uses the 3B backup runner (STU=3b). This is the pivot target after the 8B/14B base CD finished.
# Launched by pivot_to_3b_xor.sh once the 14B server + 8B run are torn down and all 8 GPUs are free.
#   nohup bash overnight_3b_xor.sh >> logs/overnight_3b_xor.master.log 2>&1 &
# ============================================================================================
set -u
cd "$(dirname "$0")"
unset OLMO_TEACHER_URL OLMO_TEACHER_MODEL          # COLOCATED teacher (not served)
export ICLR_TEACHERS=8b ICLR_METHODS="sft opd"     # 8B teacher; CD then OPCD
export OPD_GMEM="${OPD_GMEM:-0.20}"                 # 3B student: OPCD colocated engine OOMs at 0.30 -> 0.20
export NPROC=8 TRAIN_GPUS=0,1,2,3,4,5,6,7 EVAL_GPUS=0,1,2,3,4,5,6,7
ts(){ date +'%Y-%m-%d %H:%M:%S'; }
echo "################ 3B/8B base_xor START $(ts) (colocated 8B teacher, 8-way) ################"
bash run_iclr_ministral.sh.3b_bak base_xor
echo "################ 3B/8B base_xor DONE $(ts) ################"
