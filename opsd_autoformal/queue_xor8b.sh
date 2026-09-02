#!/bin/bash
# Queue ProverQA base_xor 8b {sft,opd} on THIS box AFTER the FOLIO 8b-vocab run finishes (GPUs freed).
# Uses run_iclr_table.sh base_xor with the SAME config as the existing 1.7b/4b base_xor cells (verified:
# 8192 gen==train==eval budget, temp 0.7 gen/rollout/eval, 8 eval samples, 400 steps / save-50,
# forward-KL beta 0, jsd-clip off, LoRA r64/a128 all-linear, ALL 1200 rows --no-gold-filter, BARE_STMT=1,
# 8b-OPD --gpu-mem 0.25) -> fully comparable to 1.7b/4b. NVLS/IB/LD_PRELOAD are set for THIS box's 8-way
# DeepSpeed (numerics-neutral: transport + cpu_adam GLIBCXX only; run_iclr_table.sh omits them).
#   Usage: nohup bash queue_xor8b.sh <folio_8b_vocab_pid> > logs/xor8b_queued.log 2>&1 &
cd "$(dirname "$0")"
WAITPID="${1:?need the FOLIO 8b-vocab wrapper pid to wait on}"
echo "[queue] waiting for FOLIO 8b-vocab pid $WAITPID to finish before ProverQA base_xor 8b... $(date)"
while kill -0 "$WAITPID" 2>/dev/null; do sleep 60; done
echo "[queue] FOLIO run finished -> launching ProverQA base_xor 8b {sft,opd} $(date)"
NCCL_IB_DISABLE=1 NCCL_NVLS_ENABLE=0 LD_PRELOAD=/lib/x86_64-linux-gnu/libstdc++.so.6 \
  ICLR_TEACHERS="8b" ICLR_METHODS="sft opd" bash run_iclr_table.sh base_xor
echo "[queue] base_xor 8b COMPLETE $(date)"
