#!/bin/bash
# Re-eval 14 ProntoQA in-domain CD (soft-KL SFT) peak checkpoints at DOUBLED budget --max-new 16384.
# Eval-only on existing peak-by-8192 adapters (already downloaded to /opt/dlami/nvme/pq16k/<cell>).
# 8-GPU work-queue (GPUs 0-7). Resumable: skips cells whose eval jsonl already has 2400 rows.
# Mirrors eval_pq2pronto.sh flags; only --max-new changes (8192 -> 16384) and tag=pq16k_<cell>.
set -u
cd /home/ubuntu/hantaoyu/opsd_autoformal
export BARE_STMT=1
export PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH
export HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/hantaoyu/.venv/bin/python
DST=/opt/dlami/nvme/pq16k
mkdir -p logs
STATUS=logs/pq16k_driver.status
: > "$STATUS"

# cells from the peaks manifest (col2 = cell name)
mapfile -t ALLCELLS < <(awk '{print $2}' /tmp/pq16k_peaks.txt)

rows_ok() {  # $1=cell -> 0 if jsonl has exactly 2400 rows
  local f="results/eval_pq16k_$1.jsonl"
  [ -s "$f" ] || return 1
  [ "$(wc -l < "$f")" = "2400" ]
}

CELLS=()
for c in "${ALLCELLS[@]}"; do
  if rows_ok "$c"; then echo "SKIP $c (2400 rows present)" >> "$STATUS"; else CELLS+=("$c"); fi
done
echo "PENDING ${#CELLS[@]} cells at $(date +%T)" >> "$STATUS"

launch() {  # $1=cell $2=gpu ; backgrounds eval
  CUDA_VISIBLE_DEVICES="$2" \
    $PY eval.py --model Qwen/Qwen3-1.7B --adapter "$DST/$1" \
      --data data/prontoqa_test.json --tag "pq16k_$1" \
      --tp 1 --temperature 0.7 --n-samples 8 --max-new 16384 --gpu-mem 0.9 --enforce-eager \
      > "logs/pq16k_$1.log" 2>&1 &
}

GPUS=(0 1 2 3 4 5 6 7)
declare -A pid_of cell_of
idx=0
for g in "${GPUS[@]}"; do
  [ $idx -lt ${#CELLS[@]} ] || break
  launch "${CELLS[$idx]}" "$g"; pid_of[$g]=$!; cell_of[$g]="${CELLS[$idx]}"
  echo "START ${CELLS[$idx]} gpu=$g pid=${pid_of[$g]} $(date +%T)" >> "$STATUS"
  idx=$((idx+1)); sleep 5   # stagger to dodge vLLM startup cache race (enforce-eager already disables graph capture)
done
while :; do
  running=0
  for g in "${GPUS[@]}"; do
    p="${pid_of[$g]:-}"
    [ -n "$p" ] || continue
    if kill -0 "$p" 2>/dev/null; then running=1; continue; fi
    c="${cell_of[$g]}"
    if rows_ok "$c"; then echo "DONE $c gpu=$g $(date +%T)" >> "$STATUS"
    else echo "FAIL $c gpu=$g (rows!=2400) $(date +%T)" >> "$STATUS"; fi
    if [ $idx -lt ${#CELLS[@]} ]; then
      launch "${CELLS[$idx]}" "$g"; pid_of[$g]=$!; cell_of[$g]="${CELLS[$idx]}"
      echo "START ${CELLS[$idx]} gpu=$g pid=${pid_of[$g]} $(date +%T)" >> "$STATUS"
      idx=$((idx+1)); running=1; sleep 5
    else
      unset 'pid_of[$g]'
    fi
  done
  [ $running -eq 0 ] && break
  sleep 15
done
echo "ALL_DONE $(date +%T)" >> "$STATUS"
