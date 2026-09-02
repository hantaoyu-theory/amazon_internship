#!/bin/bash
# Stage B: eval 42 peak ProverQA adapters on ProntoQA (OOD), 6-GPU work-queue (GPUs 0-5).
# Resumable: skips cells whose results/eval_pw2pronto_<cell>.jsonl already has 2400 rows.
# Replicates run_iclr_table.sh OOD eval flags exactly (only --data changes to ProntoQA).
set -u
cd /home/ubuntu/hantaoyu/opsd_autoformal
export BARE_STMT=1
export PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH
export HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/hantaoyu/.venv/bin/python
DST=/opt/dlami/nvme/pw2pronto
mkdir -p logs /opt/dlami/nvme/vllm_cache
STATUS=logs/pw2pronto_driver.status
: > "$STATUS"

TEACHERS="${TEACHERS:-1.7b 4b 8b}"
PRIVS="base gold base_syntax base_xor base_fadrop base_fascope base_coref"
METHODS="${METHODS:-opd}"

rows_ok() {  # $1=cell -> 0 if jsonl has exactly 2400 rows
  local f="results/eval_pw2pronto_$1.jsonl"
  [ -s "$f" ] || return 1
  [ "$(wc -l < "$f")" = "2400" ]
}

# Build pending cell list (skip already-complete)
CELLS=()
for T in $TEACHERS; do for PRIV in $PRIVS; do for M in $METHODS; do
  c="qwen3_1.7b_seeing_${T}_${PRIV}_${M}"
  if rows_ok "$c"; then echo "SKIP $c (2400 rows present)" >> "$STATUS"; else CELLS+=("$c"); fi
done; done; done
echo "PENDING ${#CELLS[@]} cells at $(date +%T)" >> "$STATUS"

launch() {  # $1=cell $2=gpu ; backgrounds eval, sets $! in caller
  # --enforce-eager: skip torch.compile + CUDA-graph capture. At 8-way concurrency the graph-capture
  # phase deadlocks on this box (documented cache-race); eager sidesteps it and is numerics-neutral.
  CUDA_VISIBLE_DEVICES="$2" \
    $PY eval.py --model Qwen/Qwen3-1.7B --adapter "$DST/$1" \
      --data data/prontoqa_test.json --tag "pw2pronto_$1" \
      --tp 1 --temperature 0.7 --n-samples 8 --max-new 8192 --gpu-mem 0.9 --enforce-eager \
      > "logs/pw2pronto_$1.log" 2>&1 &
}

GPUS=(0 1 2 3 4 5 6 7)
declare -A pid_of cell_of
idx=0
# initial fill
for g in "${GPUS[@]}"; do
  [ $idx -lt ${#CELLS[@]} ] || break
  launch "${CELLS[$idx]}" "$g"; pid_of[$g]=$!; cell_of[$g]="${CELLS[$idx]}"
  echo "START ${CELLS[$idx]} gpu=$g pid=${pid_of[$g]} $(date +%T)" >> "$STATUS"
  idx=$((idx+1)); sleep 2
done
# drain + refill
while :; do
  running=0
  for g in "${GPUS[@]}"; do
    p="${pid_of[$g]:-}"
    [ -n "$p" ] || continue
    if kill -0 "$p" 2>/dev/null; then running=1; continue; fi
    # slot g finished
    c="${cell_of[$g]}"
    if rows_ok "$c"; then echo "DONE $c gpu=$g $(date +%T)" >> "$STATUS"
    else echo "FAIL $c gpu=$g (rows!=2400) $(date +%T)" >> "$STATUS"; fi
    if [ $idx -lt ${#CELLS[@]} ]; then
      launch "${CELLS[$idx]}" "$g"; pid_of[$g]=$!; cell_of[$g]="${CELLS[$idx]}"
      echo "START ${CELLS[$idx]} gpu=$g pid=${pid_of[$g]} $(date +%T)" >> "$STATUS"
      idx=$((idx+1)); running=1
    else
      unset 'pid_of[$g]'
    fi
  done
  [ $running -eq 0 ] && break
  sleep 15
done
echo "ALL_DONE $(date +%T)" >> "$STATUS"
