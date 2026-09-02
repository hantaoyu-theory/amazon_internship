#!/bin/bash
# Wave-5 (overnight breadth): diverse per-premise-fidelity candidates beyond completeness.
# EARLY-STOP the moment any best-step CWA pass4 > GOLD (84.2). base=77.3.
set -u; cd /home/ubuntu/hantaoyu/opsd_autoformal
export BARE_STMT=1 PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf PYTHONUNBUFFERED=1
PY=/home/ubuntu/hantaoyu/.venv/bin/python3
AB=results/iclr_pronto_think; mkdir -p "$AB" logs
SUM=$AB/search_summary.txt; GOLD=84.2
W=${WAIT_PID:-1767884}
GATE=80
CANDS="base_complete_ground base_complete_neg base_complete_nohalluc base_goldshape base_complete_concise base_groundfacts"
ts(){ date -u +%H:%M:%S; }
say(){ echo "$@" | tee -a "$SUM"; }
gt(){ awk "BEGIN{exit !($1>$2)}"; }
bestcwa_val(){ local tag="$1" best=-1 p rj
  for rj in $AB/eval_${tag}_s*.jsonl; do [ -s "$rj" ] || continue
    p=$(FOL_PROVER=./bin/vampire $PY cwa_p4.py "$rj" 2>/dev/null | grep -oE "pass4=[0-9.]+" | cut -d= -f2)
    [ -z "$p" ] && continue; gt "$p" "$best" && best=$p; done
  echo "$best"; }
trace_acc(){ $PY - "$1" <<'PYEOF'
import json,sys
rows=[json.loads(l) for l in open(sys.argv[1])]; n=len(rows)
print(f"{sum(1 for r in rows if r.get('answer_correct'))/n*100:.1f}")
PYEOF
}
say "################ WAVE-5 waiting for wave-4 (pid $W) $(ts) ################"
while kill -0 "$W" 2>/dev/null; do sleep 300; done
BEST=$(grep -oE "pass4=[0-9.]+" "$SUM" | cut -d= -f2 | sort -rn | head -1)
say "################ WAVE-5 START $(ts) — best so far ${BEST:-none}/gold $GOLD ################"
gt "${BEST:-0}" "$GOLD" && { say "  prior candidate already beat gold — stop."; exit 0; }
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
  BV=$(bestcwa_val iclr_${H}_sft_8b); say "  [CWA] $H best-step CWA pass4=$BV (gold $GOLD)"
  if gt "$BV" "$GOLD"; then say "  *** $H BEATS GOLD ($BV > $GOLD) ***"; touch "$AB/BEAT_GOLD_$H"; say "################ WAVE-5 STOP — WINNER $H $(ts) ################"; exit 0; fi
  say "################ CAND $H DONE $(ts) ################"
done
say "################ WAVE-5 COMPLETE $(ts) — no winner ################"
