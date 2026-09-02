#!/bin/bash
# OPSD (on-policy, model-as-scorer) for the ladder table's OPSD column.
#   student <S> rolls out live (NL-only, BARE); teacher = frozen <T> + GOLD (tier-3) scores the rollouts.
#   T==S -> self-teacher (LoRA off, no --teacher-model-path). T>S -> cross-model frozen teacher.
# Fills the "Model as scorer (OPD)" cell for the "<T> with gold reasoning" row of the "Model (<S>)" table.
#   Usage: ./run_opsd_ladder.sh <student S> <teacher T>   e.g.  ./run_opsd_ladder.sh 1.7b 4b
set -e
cd "$(dirname "$0")"
S="${1:?usage: <student> <teacher>}"; T="${2:?need teacher}"
mdl(){ case "$1" in 1.7b) echo Qwen/Qwen3-1.7B;; 4b) echo Qwen/Qwen3-4B;; 8b) echo Qwen/Qwen3-8B;; 14b) echo Qwen/Qwen3-14B;; 32b) echo Qwen/Qwen3-32B;; *) echo BAD;; esac; }
MS=$(mdl "$S"); MT=$(mdl "$T")
[ "$MS" = BAD ] || [ "$MT" = BAD ] && { echo "bad size"; exit 1; }
export BARE_STMT=1 PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NCCL_SOCKET_IFNAME=enp71s0 NCCL_P2P_DISABLE=0 NCCL_SHM_DISABLE=0 VLLM_DISABLE_CUSTOM_ALL_REDUCE=1
PY=/home/ubuntu/hantaoyu/.venv/bin/python3; ACC=/home/ubuntu/hantaoyu/.venv/bin/accelerate
TRAIN=data/proverqa_train.json; TEST=data/proverqa_test.json; AB=results/ab_opsd; mkdir -p "$AB" logs; ts(){ date +%H:%M:%S; }
TAG=opsd_${S}stu_gold_teacher${T}
OUT=/opt/dlami/nvme/ckpt_ladder/ckpt_${TAG}; rm -rf "$OUT"; rm -f "$AB"/eval_${TAG}_s*.jsonl results/eval_${TAG}_s*.jsonl 2>/dev/null

# teacher path: cross-model only when T != S
XARG=""; [ "$T" != "$S" ] && XARG="--teacher-model-path $MT"
# colocate vLLM (student rollouts). tp1 gpu-mem 0.5 for <=14b student; students here are 1.7b/4b so tp1.
echo "[$TAG] OPSD student=$S teacher=$T (gold) $XARG $(ts)"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 $ACC launch --config_file accelerate.yaml --num_processes 8 --main_process_port 13498 \
  opsd_train.py --model "$MS" --data "$TRAIN" --tier 3 --no-gold-filter $XARG \
  --vllm-mode colocate --gpu-mem 0.5 \
  --bs 1 --grad-accum 1 --max-completion 8192 --max-prompt 1280 \
  --jsd-clip 1000000000 --beta 0.0 --temperature 1.1 \
  --lora-targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
  --out "$OUT" --save-steps 50 --save-limit 20 --max-steps 400 > logs/${TAG}_train.log 2>&1
echo "[$TAG] ckpts $(ls -d $OUT/checkpoint-* 2>/dev/null|wc -l)"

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
echo "OPSD_${S}stu_teacher${T}_DONE $(ts)"
