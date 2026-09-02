#!/bin/bash
# BASE (untrained) eval on ProverQA test + CF, for one size. Same protocol as the checkpoint evals
# in run_selfdistill_priv.sh (temp 0, thinking on, large budget). Tag uses _s0 so ingest_cell.py's
# eval_<tag>_s* glob matches. Base has NO adapters — the registry folder stores eval artifacts only.
# Usage: ./run_base_eval.sh <1.7b|4b|8b|14b|32b>
set -u
SZ="${1:?usage: run_base_eval.sh <size>}"
cd "$(dirname "$0")"
PY="${PY:-/home/ubuntu/hantaoyu/.venv/bin/python3}"
export HF_HOME="${HF_HOME:-/opt/dlami/nvme/hf}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
case "$SZ" in
  1.7b) M="Qwen/Qwen3-1.7B"; TP=1;;
  4b)   M="Qwen/Qwen3-4B";   TP=1;;
  8b)   M="Qwen/Qwen3-8B";   TP=1;;
  14b)  M="Qwen/Qwen3-14B";  TP=1;;
  32b)  M="Qwen/Qwen3-32B";  TP=2;;
  *) echo "bad size $SZ"; exit 1;;
esac
TEST=data/proverqa_test.json; CF=data/proverqa_cf_eval.json
mkdir -p logs results
TAG=base_${SZ}
# registry-safety: clear stale base eval for this tag
rm -f results/eval_${TAG}_s*.jsonl results/eval_cf_${TAG}_s*.jsonl 2>/dev/null
if [ "$SZ" = 32b ]; then GA=0,1; else GA=0; fi
echo "===== [$TAG] BASE eval ($M) ====="
CUDA_VISIBLE_DEVICES=$GA $PY eval.py --model "$M" --data "$TEST" --tag ${TAG}_s0 \
  --tp $TP --temperature 0 --max-new 8192 --gpu-mem 0.9 > logs/eval_${TAG}_s0.log 2>&1
CUDA_VISIBLE_DEVICES=$GA $PY eval.py --model "$M" --data "$CF" --tag cf_${TAG}_s0 \
  --tp $TP --temperature 0 --max-new 8192 --gpu-mem 0.9 > logs/eval_cf_${TAG}_s0.log 2>&1
echo "[$TAG] DONE — test:$(ls results/eval_${TAG}_s*.jsonl 2>/dev/null|wc -l) cf:$(ls results/eval_cf_${TAG}_s*.jsonl 2>/dev/null|wc -l)"
# ingest to the base registry folder (no adapters; eval_scores + rollouts + meta/stats)
$PY ingest_cell.py --config qwen3_${SZ}_proverqa_base --tag ${TAG} --size ${SZ} --obj base --priv none

# ---------- BASE TRAIN-SET REASONING TRACE (un-privileged self-trace; control for gold/skel/vocab traces) ----------
# Same protocol as the privilege traces: gen.py on the 1200-row TRAIN set, temp 0.7, no --privileged/--hint.
BTRACE=results/traj_base_${SZ}.jsonl
if [ ! -s "$BTRACE" ]; then
  echo "[$TAG] gen base train-set trace -> $BTRACE"
  CUDA_VISIBLE_DEVICES=$GA $PY gen.py --model "$M" --data data/proverqa_train.json --n 1200 \
    --max-new 8192 --temperature 0.7 --tp $TP --out "$BTRACE" > logs/gen_base_${SZ}.log 2>&1
fi
# store to the base trace folder (local + S3), mirroring the privilege-trace layout
TRDIR=registry/qwen3_proverqa/trace/trace_qwen3_${SZ}_proverqa_base
S3TR=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_proverqa/trace/trace_qwen3_${SZ}_proverqa_base
if [ -s "$BTRACE" ]; then
  mkdir -p "$TRDIR"; cp "$BTRACE" "$TRDIR/"
  grep -h "^\[gen\]" logs/gen_base_${SZ}.log 2>/dev/null | tail -1 > "$TRDIR/gen_stats.txt"
  rm -f "$TRDIR/.keep"
  aws s3 sync "$TRDIR/" "$S3TR/" --region eu-south-1 --delete --only-show-errors && \
    echo "[$TAG] base trace stored -> $TRDIR + S3 ($(wc -l <$BTRACE) rows)" || echo "[$TAG] !!! base trace S3 push FAILED"
else
  echo "[$TAG] !!! base trace gen produced nothing — check logs/gen_base_${SZ}.log"
fi
