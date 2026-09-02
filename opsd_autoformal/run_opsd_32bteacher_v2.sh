#!/bin/bash
# 32B-TEACHER OPSD, v2: LOCAL full-softmax KL (SAME objective that gave 14B-teacher OPSD 77.0), fixing
# the served-top-K collapse. Single training process (num_processes=1) so exactly ONE 32B teacher loads,
# SHARDED across all 8 GPUs via device_map=auto (TEACHER_DEVICE_MAP=auto). Student (1.7b/4b) trains in
# that same process; its colocate vLLM engine uses a small gpu-mem frac to coexist with the 32B shards.
#   Usage: ./run_opsd_32bteacher_v2.sh <1.7b|4b>
set -e
cd "$(dirname "$0")"
S="${1:?usage: <1.7b|4b>}"
case "$S" in 1.7b) MS=Qwen/Qwen3-1.7B;; 4b) MS=Qwen/Qwen3-4B;; *) echo bad; exit 1;; esac
MT=Qwen/Qwen3-32B
export BARE_STMT=1 PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NCCL_SOCKET_IFNAME=enp71s0 NCCL_P2P_DISABLE=0 NCCL_SHM_DISABLE=0
export VLLM_DISABLE_CUSTOM_ALL_REDUCE=1 VLLM_ALLREDUCE_USE_SYMM_MEM=0
export TEACHER_DEVICE_MAP=auto          # <<< shard the frozen 32B teacher across all 8 GPUs (local full-softmax KL)
PY=/home/ubuntu/hantaoyu/.venv/bin/python3; ACC=/home/ubuntu/hantaoyu/.venv/bin/accelerate
TRAIN=data/proverqa_train.json; TEST=data/proverqa_test.json; AB=results/ab_opsd; mkdir -p "$AB" logs; ts(){ date +%H:%M:%S; }
TAG=opsd_${S}stu_gold_teacher32b
OUT=/opt/dlami/nvme/ckpt_ladder/ckpt_${TAG}; rm -rf "$OUT"; rm -f "$AB"/eval_${TAG}_s*.jsonl results/eval_${TAG}_s*.jsonl 2>/dev/null

# single process, all 8 GPUs visible (teacher shards across them; student + colocate engine coexist).
echo "[$TAG] 32B-teacher OPSD v2 (device_map teacher, full-softmax KL), student=$S $(ts)"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 $ACC launch --config_file accelerate_single.yaml --num_processes 1 --main_process_port 13502 \
  opsd_train.py --model "$MS" --data "$TRAIN" --tier 3 --no-gold-filter \
  --teacher-model-path "$MT" \
  --vllm-mode colocate --gpu-mem 0.25 \
  --bs 1 --grad-accum 1 --max-completion 8192 --max-prompt 1280 \
  --jsd-clip 1000000000 --beta 0.0 --temperature 1.1 \
  --lora-targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
  --out "$OUT" --save-steps 50 --save-limit 20 --max-steps 400 > logs/${TAG}_v2_train.log 2>&1
echo "[$TAG] ckpts $(ls -d $OUT/checkpoint-* 2>/dev/null|wc -l)"

# eval each ckpt (teacher freed; student-only eval, 8-way)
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
echo "OPSD32BV2_${S}_DONE $(ts)"
