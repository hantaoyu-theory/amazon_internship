#!/bin/bash
# 32B-TEACHER OPSD via a SERVED teacher (single node, GPU-split): serve Qwen3-32B tp=4 on GPUs 0-3,
# train the small student (1.7b/4b) on GPUs 4-7 which rolls out on-policy; the served 32B scores those
# rollouts conditioned on GOLD (tier-3 teacher-text) via top-K forward-KL (opd_scorer). Fills the
# "32B with gold reasoning -> OPSD" cell for the Model(<student>) table.
#   Usage: ./run_opsd_32bteacher.sh <1.7b|4b>
# NOTE: top-K KL (K=20), NOT full-dist — the other OPSD cells (<=14b teacher) used local full-softmax.
#       Footnote this in the table. Verified-good 32B serve recipe: tp4 + symm-mem off + eager.
set -e
cd "$(dirname "$0")"
S="${1:?usage: <1.7b|4b>}"
case "$S" in 1.7b) MS=Qwen/Qwen3-1.7B;; 4b) MS=Qwen/Qwen3-4B;; *) echo bad; exit 1;; esac
MT=Qwen/Qwen3-32B; PORT=8137
export BARE_STMT=1 PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NCCL_SOCKET_IFNAME=enp71s0 NCCL_P2P_DISABLE=0 NCCL_SHM_DISABLE=0
export VLLM_DISABLE_CUSTOM_ALL_REDUCE=1 VLLM_ALLREDUCE_USE_SYMM_MEM=0
PY=/home/ubuntu/hantaoyu/.venv/bin/python3; ACC=/home/ubuntu/hantaoyu/.venv/bin/accelerate
VLLM=/home/ubuntu/hantaoyu/.venv/bin/vllm
TRAIN=data/proverqa_train.json; TEST=data/proverqa_test.json; AB=results/ab_opsd; mkdir -p "$AB" logs
TAG=opsd_${S}stu_gold_teacher32b; ts(){ date +%H:%M:%S; }

# ---- serve 32B on GPUs 0-3 (tp4), background ----
echo "[$TAG] serving 32B tp4 on GPU0-3 $(ts)"
CUDA_VISIBLE_DEVICES=0,1,2,3 $VLLM serve "$MT" --tensor-parallel-size 4 --port $PORT \
  --gpu-memory-utilization 0.85 --enforce-eager --max-model-len 12288 --disable-log-requests \
  > logs/${TAG}_serve.log 2>&1 &
SERVE_PID=$!
# wait until the server is up (/v1/models responds)
for i in $(seq 1 120); do
  curl -s "http://localhost:$PORT/v1/models" >/dev/null 2>&1 && { echo "[$TAG] server up after ${i}0s"; break; }
  sleep 10
  kill -0 $SERVE_PID 2>/dev/null || { echo "[$TAG] SERVER DIED — see logs/${TAG}_serve.log"; exit 1; }
done
curl -s "http://localhost:$PORT/v1/models" >/dev/null 2>&1 || { echo "[$TAG] server never came up"; kill -9 $SERVE_PID 2>/dev/null; exit 1; }

# ---- train student on GPUs 4-7 (4 procs), on-policy; teacher = served 32B scoring rollouts under GOLD (tier3) ----
OUT=/opt/dlami/nvme/ckpt_ladder/ckpt_${TAG}; rm -rf "$OUT"; rm -f "$AB"/eval_${TAG}_s*.jsonl results/eval_${TAG}_s*.jsonl 2>/dev/null
echo "[$TAG] train student=$S (GPU4-7), teacher=served-32B+gold $(ts)"
CUDA_VISIBLE_DEVICES=4,5,6,7 $ACC launch --config_file accelerate.yaml --num_processes 4 --main_process_port 13500 \
  opsd_train.py --model "$MS" --data "$TRAIN" --tier 3 --no-gold-filter \
  --teacher-url "http://localhost:$PORT" --teacher-model "$MT" --teacher-topk 20 \
  --vllm-mode colocate --gpu-mem 0.45 \
  --bs 1 --grad-accum 1 --max-completion 8192 --max-prompt 1280 \
  --jsd-clip 1000000000 --beta 0.0 --temperature 1.1 \
  --lora-targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
  --out "$OUT" --save-steps 50 --save-limit 20 --max-steps 400 > logs/${TAG}_train.log 2>&1
echo "[$TAG] ckpts $(ls -d $OUT/checkpoint-* 2>/dev/null|wc -l)"
kill -9 $SERVE_PID 2>/dev/null; sleep 5   # free the 32B server GPUs for eval

# ---- eval each ckpt (student only, all 8 GPUs now free) ----
i=0
for ck in $(ls -d $OUT/checkpoint-* 2>/dev/null|sort -t- -k2 -n); do
  [ -f "$ck/adapter_model.safetensors" ]||continue; st=$(basename $ck|sed 's/.*-//')
  CUDA_VISIBLE_DEVICES=$((i%8)) $PY eval.py --model "$MS" --adapter "$ck" --data "$TEST" --tag ${TAG}_s${st} \
    --tp 1 --temperature 0 --max-new 8192 --gpu-mem 0.9 > logs/eval_${TAG}_s${st}.log 2>&1 & i=$((i+1)); [ $((i%8)) -eq 0 ] && wait
done; wait
mv results/eval_${TAG}_s*.jsonl "$AB/" 2>/dev/null
echo "=== [$TAG] per-step z3 ==="
for f in $(ls $AB/eval_${TAG}_s*.jsonl 2>/dev/null|sort -t s -k2 -n); do st=$(echo $f|grep -oE '_s[0-9]+'|grep -oE '[0-9]+')
  $PY -c "import json;r=[json.loads(l) for l in open('$f')];print(f'  s{\"$st\":<4} {100*sum(1 for x in r if x.get(chr(97)+chr(110)+chr(115)+chr(119)+chr(101)+chr(114)+chr(95)+chr(99)+chr(111)+chr(114)+chr(114)+chr(101)+chr(99)+chr(116)))/len(r):.1f}')"; done
echo "OPSD_${S}stu_teacher32b_DONE $(ts)"
