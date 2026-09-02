#!/bin/bash
# ProntoQA 16384 re-eval, SHARDED across instances. Each box evals its shard of results/reeval_manifest.json
# (ProntoQA-target cells) at --max-new 16384 and uploads each rollout to a shared S3 dir; the coordinator
# CWA-scores centrally (gather_score_reeval.sh). SHARD_ID/SHARD_N select the shard (default 0/1 = all).
#   SHARD_ID=0 SHARD_N=3 bash reeval_pronto16k.sh   # this box
#   SHARD_ID=1 SHARD_N=3 ...                          # inst2
#   SHARD_ID=2 SHARD_N=3 ...                          # inst3
# Relaunch-safe: skips any cell whose rollout is already on S3 (dedups across boxes + resumes).
set -u; cd "$(dirname "$0")"
SHARD_ID=${SHARD_ID:-0}; SHARD_N=${SHARD_N:-1}
VENV=/home/ubuntu/hantaoyu/.venv
export PATH=$VENV/bin:$PATH HF_HOME=/opt/dlami/nvme/hf BARE_STMT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
REGION=eu-south-1; DATA=data/prontoqa_test.json
OUT=/opt/dlami/nvme/reeval16k; mkdir -p $OUT/ckpt $OUT/roll $OUT/vcache logs
BUCKET=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry
ROLLS3=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/reeval16k_pronto/roll
LOG=logs/reeval_pronto16k_sh${SHARD_ID}of${SHARD_N}.log
{
echo "[reeval sh$SHARD_ID/$SHARD_N] START $(date)"
python3 -c "import json;m=json.load(open('results/reeval_manifest.json'));[print(x['reg'],x['cell']) for i,x in enumerate(m) if i%$SHARD_N==$SHARD_ID]" > $OUT/todo_sh${SHARD_ID}.txt
echo "[reeval sh$SHARD_ID] $(wc -l < $OUT/todo_sh${SHARD_ID}.txt) cells this shard"
i=0
while read reg cell; do
  aws s3 ls $ROLLS3/eval_reeval16k_${cell}.jsonl --region $REGION >/dev/null 2>&1 && { echo "[reeval] $cell already on S3, skip"; continue; }
  b=$BUCKET/$reg/checkpoint/$cell/soft/seed1
  peak=$(aws s3 cp $b/stats.json - --region $REGION 2>/dev/null | python3 -c "import sys,json;print(json.load(sys.stdin).get('peak_step',''))" 2>/dev/null)
  [ -z "$peak" ] && { echo "[reeval] $cell no peak SKIP"; continue; }
  d=$OUT/ckpt/$cell
  [ -f $d/adapter_model.safetensors ] || aws s3 cp $b/checkpoints/checkpoint-$peak/ $d/ --recursive --region $REGION --exclude "*" --include "adapter_model.safetensors" --include "adapter_config.json" --only-show-errors
  [ -f $d/adapter_model.safetensors ] || { echo "[reeval] $cell adapter FAIL"; continue; }
  g=$((i%8))
  ( CUDA_VISIBLE_DEVICES=$g VLLM_CACHE_ROOT=$OUT/vcache/$g $VENV/bin/python eval.py --model Qwen/Qwen3-1.7B \
      --adapter $d --data $DATA --tag reeval16k_${cell} --tp 1 --temperature 0.7 --n-samples 8 \
      --max-new 16384 --gpu-mem 0.9 --enforce-eager > logs/reeval_${cell}.log 2>&1 \
    && mv results/eval_reeval16k_${cell}.jsonl $OUT/roll/ 2>/dev/null \
    && aws s3 cp $OUT/roll/eval_reeval16k_${cell}.jsonl $ROLLS3/eval_reeval16k_${cell}.jsonl --region $REGION --only-show-errors \
    && echo "[reeval] $cell DONE+uploaded $(date +%H:%M)" || echo "[reeval] $cell EVAL FAIL" ) &
  i=$((i+1)); sleep 3; [ $((i%8)) -eq 0 ] && wait
done < $OUT/todo_sh${SHARD_ID}.txt
wait
echo "[reeval sh$SHARD_ID] SHARD DONE $(date) — uploaded $(ls $OUT/roll/*.jsonl 2>/dev/null|wc -l) local rollouts"
} >> $LOG 2>&1
