#!/bin/bash
# COLLIDED-CELL fix for the ProntoQA-16384 re-eval. The 12 1.7b-teacher cells exist in BOTH registries
# (in-domain qwen3_prontoqa_indomain + OOD qwen3_proverqa_newprompt) under the SAME cell name, so the
# original driver's rollout filename eval_reeval16k_<cell>.jsonl collided — one variant overwrote/skipped
# the other. This driver re-runs those 24 entries (12 pairs) keyed by <kind>_<cell> so in-domain and OOD
# never share a filename. The 28 unique-name cells are untouched (already correct on S3).
#   SHARD_ID=0 SHARD_N=3 bash reeval_collided16k.sh   # this box
#   SHARD_ID=1 SHARD_N=3 ...                            # inst2
#   SHARD_ID=2 SHARD_N=3 ...                            # inst3
# Relaunch-safe: skips any <kind>_<cell> already on shared S3.
set -u; cd "$(dirname "$0")"
SHARD_ID=${SHARD_ID:-0}; SHARD_N=${SHARD_N:-1}
VENV=${VENV:-/home/ubuntu/hantaoyu/.venv}   # OVERRIDE: export VENV=<vLLM>=0.17 env> if .venv is 0.8.4 (LoRALRUCache crash)
export PATH=$VENV/bin:$PATH HF_HOME=/opt/dlami/nvme/hf BARE_STMT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
REGION=eu-south-1; DATA=data/prontoqa_test.json
OUT=/opt/dlami/nvme/reeval16k; mkdir -p $OUT/ckpt $OUT/roll $OUT/vcache logs
BUCKET=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry
ROLLS3=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/reeval16k_pronto/roll
MANIFEST=results/reeval_manifest_collided.json
LOG=logs/reeval_collided16k_sh${SHARD_ID}of${SHARD_N}.log
{
echo "[collided sh$SHARD_ID/$SHARD_N] START $(date)"
python3 -c "import json;m=json.load(open('$MANIFEST'));[print(x['reg'],x['cell'],x['kind']) for i,x in enumerate(m) if i%$SHARD_N==$SHARD_ID]" > $OUT/todo_coll_sh${SHARD_ID}.txt
echo "[collided sh$SHARD_ID] $(wc -l < $OUT/todo_coll_sh${SHARD_ID}.txt) cells this shard"
i=0
while read reg cell kind; do
  KEY=${kind}_${cell}
  aws s3 ls $ROLLS3/eval_reeval16k_${KEY}.jsonl --region $REGION >/dev/null 2>&1 && { echo "[collided] $KEY already on S3, skip"; continue; }
  b=$BUCKET/$reg/checkpoint/$cell/soft/seed1
  peak=$(aws s3 cp $b/stats.json - --region $REGION 2>/dev/null | python3 -c "import sys,json;print(json.load(sys.stdin).get('peak_step',''))" 2>/dev/null)
  [ -z "$peak" ] && { echo "[collided] $KEY no peak SKIP"; continue; }
  d=$OUT/ckpt/$KEY   # kind-qualified local dir: in-domain and OOD adapters never share a dir
  [ -f $d/adapter_model.safetensors ] || aws s3 cp $b/checkpoints/checkpoint-$peak/ $d/ --recursive --region $REGION --exclude "*" --include "adapter_model.safetensors" --include "adapter_config.json" --only-show-errors
  [ -f $d/adapter_model.safetensors ] || { echo "[collided] $KEY adapter FAIL"; continue; }
  g=$((i%8))
  ( CUDA_VISIBLE_DEVICES=$g VLLM_CACHE_ROOT=$OUT/vcache/$g $VENV/bin/python eval.py --model Qwen/Qwen3-1.7B \
      --adapter $d --data $DATA --tag reeval16k_${KEY} --tp 1 --temperature 0.7 --n-samples 8 \
      --max-new 16384 --gpu-mem 0.9 --enforce-eager > logs/reeval_${KEY}.log 2>&1 \
    && mv results/eval_reeval16k_${KEY}.jsonl $OUT/roll/ 2>/dev/null \
    && aws s3 cp $OUT/roll/eval_reeval16k_${KEY}.jsonl $ROLLS3/eval_reeval16k_${KEY}.jsonl --region $REGION --only-show-errors \
    && echo "[collided] $KEY DONE+uploaded $(date +%H:%M)" || echo "[collided] $KEY EVAL FAIL" ) &
  i=$((i+1)); sleep 3; [ $((i%8)) -eq 0 ] && wait
done < $OUT/todo_coll_sh${SHARD_ID}.txt
wait
echo "[collided sh$SHARD_ID] SHARD DONE $(date) — $(ls $OUT/roll/eval_reeval16k_{in,ood}_*.jsonl 2>/dev/null|wc -l) kind-files local"
} >> $LOG 2>&1
