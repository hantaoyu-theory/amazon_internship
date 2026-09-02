#!/bin/bash
# ============================================================================================
# Serve the OLMo-3-32B-Think teacher for SERVED top-K forward-KL scoring (CD static-trace).
# GPUs 4,5,6,7 (TP4), port 8020. NO --served-model-name so the served name == the HF id
# (allenai/Olmo-3-32B-Think), which is exactly what run_iclr_olmo.sh passes as --teacher-model.
# HF_HOME=/opt/dlami/nvme/hf (where the probe already cached the 32B weights — avoids re-download).
# NCCL_NET_PLUGIN=none REQUIRED for TP init on this box. IDEMPOTENT: no-op if already answering.
# ============================================================================================
set -u
cd "$(dirname "$0")"
VENV=/home/ubuntu/hantaoyu/.venv_olmo
export PATH=$VENV/bin:$PATH HF_HOME=/opt/dlami/nvme/hf PYTHONUNBUFFERED=1
export NCCL_SOCKET_IFNAME=enp71s0 NCCL_NVLS_ENABLE=0 NCCL_IB_DISABLE=1 NCCL_NET_PLUGIN=none
export VLLM_DISABLE_CUSTOM_ALL_REDUCE=1 VLLM_ALLREDUCE_USE_SYMM_MEM=0 VLLM_CACHE_ROOT=/opt/dlami/nvme/vcache/serve_olmo32b
LOG=/opt/dlami/nvme/serve_olmo32b.log
NAME="Olmo-3-32B-Think"

if curl -s --max-time 8 http://0.0.0.0:8020/v1/models 2>/dev/null | grep -q "$NAME"; then
  echo "32B server already up ($NAME @ :8020)"; exit 0
fi
echo "=== (re)starting OLMo-3-32B teacher server $(date) ===" >> "$LOG"
CUDA_VISIBLE_DEVICES=4,5,6,7 nohup $VENV/bin/python -m vllm.entrypoints.openai.api_server \
  --model allenai/Olmo-3-32B-Think \
  --tensor-parallel-size 4 --gpu-memory-utilization 0.9 --max-model-len 20480 \
  --enforce-eager --port 8020 >> "$LOG" 2>&1 &
echo "32B serve PID $! -> $LOG (waiting up to 15min for ready)"
for i in $(seq 1 90); do
  sleep 10
  if curl -s --max-time 8 http://0.0.0.0:8020/v1/models 2>/dev/null | grep -q "$NAME"; then
    echo "32B server READY after ~${i}0s"; exit 0
  fi
done
echo "!! 32B server did not become ready in 900s — check $LOG"; exit 1
