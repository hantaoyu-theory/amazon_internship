#!/bin/bash
# Wave-3 ProntoQA instruction search (chains after wave-2). Completeness-centric candidates, built on the
# wave-1/2 finding that premise COMPLETENESS is the lever (base_complete 81.4, closing 60% of base->gold).
# Goal: beat 8B CD gold CWA pass4=84.2 (avg@8 95.1); base=77.3/90.9.
set -u; cd /home/ubuntu/hantaoyu/opsd_autoformal
export BARE_STMT=1 PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf PYTHONUNBUFFERED=1
PY=/home/ubuntu/hantaoyu/.venv/bin/python3
AB=results/iclr_pronto_think; mkdir -p "$AB" logs
SUM=$AB/search_summary.txt
W2=${WAIT_PID:-1432788}
GATE=80
CANDS="base_complete_fa base_complete_all base_faithful"
ts(){ date -u +%H:%M:%S; }
say(){ echo "$@" | tee -a "$SUM"; }
bestcwa(){ local tag="$1" best=-1 bs="" p rj
  for rj in $AB/eval_${tag}_s*.jsonl; do
    [ -s "$rj" ] || continue
    p=$(FOL_PROVER=./bin/vampire $PY cwa_p4.py "$rj" 2>/dev/null | grep -oE "pass4=[0-9.]+" | cut -d= -f2)
    [ -z "$p" ] && continue
    awk "BEGIN{exit !($p>$best)}" && { best=$p; bs=$(basename "$rj"); }
  done
  echo "best-step CWA pass4=$best ($bs)"
}
trace_acc(){ $PY - "$1" <<'PYEOF'
import json,sys
rows=[json.loads(l) for l in open(sys.argv[1])]; n=len(rows)
print(f"{sum(1 for r in rows if r.get('answer_correct'))/n*100:.1f}")
PYEOF
}
say "################ WAVE-3 waiting for wave-2 (pid $W2) $(ts) ################"
while kill -0 "$W2" 2>/dev/null; do sleep 300; done
say "################ WAVE-3 START (completeness-centric) $(ts) ################"
for H in $CANDS; do
  say "################ CAND $H START $(ts) ################"
  TJ=$AB/teach_8b_$H.jsonl
  if [ ! -s "$TJ" ] || [ "$(wc -l <"$TJ")" -lt 1200 ]; then
    say "  [gen] $H 8B trace $(ts)"; pids=()
    for i in $(seq 0 7); do
      CUDA_VISIBLE_DEVICES=$i $PY gen.py --model Qwen/Qwen3-8B --data data/prontoqa_train.json --n 1200 \
        --shard $i/8 --seed $i --max-new 8192 --temperature 0.7 --tp 1 --gpu-mem 0.85 \
        --hint "$H" --out "${TJ%.jsonl}.shard$i.jsonl" > "logs/gen_pronto_${H}_8b.shard$i.log" 2>&1 & pids+=($!)
    done
    rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
    { [ $rc = 0 ] && cat "${TJ%.jsonl}".shard*.jsonl > "$TJ" && rm -f "${TJ%.jsonl}".shard*.jsonl; } || { say "  GEN FAIL $H"; continue; }
  fi
  ACC=$(trace_acc "$TJ"); say "  [trace] $H acc=$ACC%"
  if ! $PY -c "import sys;sys.exit(0 if float('$ACC')>=$GATE else 1)"; then say "  SKIP $H (trace $ACC<$GATE)"; continue; fi
  say "  [train+eval] $H $(ts)"
  ICLR_TEACHERS=8b ICLR_METHODS=sft bash run_qwen_pronto_think.sh "$H" > "logs/run_pronto_$H.log" 2>&1 || say "  [run $H nonzero]"
  say "  [CWA] $H $(bestcwa iclr_${H}_sft_8b)"
  say "################ CAND $H DONE $(ts) ################"
done
say "################ WAVE-3 COMPLETE $(ts) — target gold pass4=84.2 ################"
