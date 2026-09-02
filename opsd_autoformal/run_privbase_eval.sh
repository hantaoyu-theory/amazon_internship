#!/bin/bash
# PRIV-BASE eval: base model WITH the hint prompt on the 300-problem TEST set.
# Measures the teacher/ceiling the soft-SFT student distills toward (base+hint accuracy).
# LOCAL-ONLY, results/ab_map/. Uses gen.py (which supports --privileged / --hint) on the test split.
# Usage: ./run_privbase_eval.sh <1.7b|4b>
set -u
SZ="${1:-1.7b}"
cd "$(dirname "$0")"
export HF_HOME=/opt/dlami/nvme/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
PY=/home/ubuntu/hantaoyu/.venv/bin/python3
case "$SZ" in 1.7b) M="Qwen/Qwen3-1.7B";; 4b) M="Qwen/Qwen3-4B";; *) echo bad size; exit 1;; esac
TEST=data/proverqa_test.json; AB=results/ab_map; mkdir -p "$AB" logs
# temperature 0, 300 test problems, same scorer as training-trace gen.
declare -A HINTS=( [gold]="--privileged" [mapping]="--hint mapping" [base]="" )
i=0
for name in base gold mapping; do
  OUT=$AB/privbase_${name}_${SZ//./}.jsonl
  echo "[privbase] $name -> $OUT ($(date +%H:%M:%S))"
  CUDA_VISIBLE_DEVICES=$i $PY gen.py --model "$M" --data "$TEST" --n 300 ${HINTS[$name]} \
    --max-new 8192 --temperature 0 --tp 1 --gpu-mem 0.5 --out "$OUT" > logs/privbase_${name}_${SZ//./}.log 2>&1 &
  i=$((i+1))
done
wait
echo "[privbase] DONE $(date +%H:%M:%S)"
for name in base gold mapping; do
  OUT=$AB/privbase_${name}_${SZ//./}.jsonl
  [ -s "$OUT" ] && $PY -c "import json;r=[json.loads(l) for l in open('$OUT')];print(f'  $name  {100*sum(1 for x in r if x.get(\"answer_correct\"))/len(r):.1f}%  (n={len(r)})')"
done
