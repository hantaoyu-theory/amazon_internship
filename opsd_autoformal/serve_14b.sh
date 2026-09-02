#!/bin/bash
# ============================================================================================
# Serve the Ministral-3-14B teacher for SERVED top-K forward-KL scoring (CD + OPCD).
# GPUs 6,7 (TP2), port 8020, --served-model-name m14b. The EXACT working config captured from the
# live server: enforce-eager (Pixtral/mistral3 multimodal wrapper), gpu-mem 0.9, max-len 20480.
# NCCL_NET_PLUGIN=none is REQUIRED for TP2 NCCL init on this box (aws-ofi-nccl EFA plugin segfaults).
# IDEMPOTENT: no-op if m14b already answering on :8020; otherwise (re)starts + waits until ready.
# The training runner uses GPUs 0-5 (NPROC=6), so 6,7 stay dedicated to this teacher.
# ============================================================================================
set -u
cd "$(dirname "$0")"
VENV=/home/ubuntu/hantaoyu/.venv_olmo
export PATH=$VENV/bin:$PATH HF_HOME=/opt/dlami/nvme/hf_cache PYTHONUNBUFFERED=1
export NCCL_SOCKET_IFNAME=enp71s0 NCCL_NVLS_ENABLE=0 NCCL_IB_DISABLE=1 NCCL_NET_PLUGIN=none
export VLLM_DISABLE_CUSTOM_ALL_REDUCE=1 VLLM_ALLREDUCE_USE_SYMM_MEM=0 VLLM_CACHE_ROOT=/opt/dlami/nvme/vcache/serve14b
LOG=/opt/dlami/nvme/serve14b.log

# already up + answering?
if curl -s --max-time 8 http://0.0.0.0:8020/v1/models 2>/dev/null | grep -q '"m14b"'; then
  echo "14B server already up (m14b @ :8020)"; exit 0
fi

echo "=== (re)starting 14B teacher server $(date) ===" >> "$LOG"
CUDA_VISIBLE_DEVICES=6,7 nohup $VENV/bin/python -m vllm.entrypoints.openai.api_server \
  --model mistralai/Ministral-3-14B-Reasoning-2512 --served-model-name m14b \
  --tensor-parallel-size 2 --gpu-memory-utilization 0.9 --max-model-len 20480 \
  --enforce-eager --port 8020 >> "$LOG" 2>&1 &
echo "14B serve PID $! -> $LOG (waiting up to 10min for ready)"
for i in $(seq 1 60); do
  sleep 10
  if curl -s --max-time 8 http://0.0.0.0:8020/v1/models 2>/dev/null | grep -q '"m14b"'; then
    echo "14B server READY after ~${i}0s"; exit 0
  fi
done
echo "!! 14B server did not become ready in 600s — check $LOG"; exit 1
