#!/bin/bash
# Wave-4 ProntoQA instruction search (chains after wave-3). Completeness pushed harder + kitchen-sink.
# EARLY-STOP: exits the moment any candidate's best-step CWA pass4 > GOLD (84.2). base=77.3.
set -u; cd /home/ubuntu/hantaoyu/opsd_autoformal
export BARE_STMT=1 PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf PYTHONUNBUFFERED=1
PY=/home/ubuntu/hantaoyu/.venv/bin/python3
AB=results/iclr_pronto_think; mkdir -p "$AB" logs
SUM=$AB/search_summary.txt; GOLD=84.2
W3=${WAIT_PID:-1654846}
GATE=80
CANDS="base_onepremise base_complete_derive base_maxfmt"
ts(){ date -u +%H:%M:%S; }
say(){ echo "$@" | tee -a "$SUM"; }
gt(){ awk "BEGIN{exit !($1>$2)}"; }      # $1>$2 ?
bestcwa_val(){ local tag="$1" best=-1 p rj
  for rj in $AB/eval_${tag}_s*.jsonl; do
    [ -s "$rj" ] || continue
    p=$(FOL_PROVER=./bin/vampire $PY cwa_p4.py "$rj" 2>/dev/null | grep -oE "pass4=[0-9.]+" | cut -d= -f2)
    [ -z "$p" ] && continue; gt "$p" "$best" && best=$p
  done
  echo "$best"
}
trace_acc(){ $PY - "$1" <<'PYEOF'
import json,sys
rows=[json.loads(l) for l in open(sys.argv[1])]; n=len(rows)
print(f"{sum(1 for r in rows if r.get('answer_correct'))/n*100:.1f}")
PYEOF
}
check_win(){ gt "$1" "$GOLD" && { say "  *** $2 BEATS GOLD: best-step CWA pass4=$1 > $GOLD ***"; touch "$AB/BEAT_GOLD_$2"; return 0; }; return 1; }

say "################ WAVE-4 waiting for wave-3 (pid $W3) $(ts) ################"
while kill -0 "$W3" 2>/dev/null; do sleep 300; done
# did any prior wave already beat gold? scan the summary's CWA lines
say "################ WAVE-4 START $(ts) — early-stop if any best-step pass4 > $GOLD ################"
BESTSOFAR=$(grep -oE "pass4=[0-9.]+" "$SUM" | cut -d= -f2 | sort -rn | head -1)
say "  best pass4 recorded so far: ${BESTSOFAR:-none} (gold $GOLD)"
if [ -n "$BESTSOFAR" ] && gt "$BESTSOFAR" "$GOLD"; then say "  A prior candidate already beat gold — stopping."; exit 0; fi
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
  gt "$ACC" "$GATE" || gt "$GATE" "$ACC" >/dev/null  # noop; keep readable
  if ! $PY -c "import sys;sys.exit(0 if float('$ACC')>=$GATE else 1)"; then say "  SKIP $H (trace $ACC<$GATE)"; continue; fi
  say "  [train+eval] $H $(ts)"
  ICLR_TEACHERS=8b ICLR_METHODS=sft bash run_qwen_pronto_think.sh "$H" > "logs/run_pronto_$H.log" 2>&1 || say "  [run $H nonzero]"
  BV=$(bestcwa_val iclr_${H}_sft_8b); say "  [CWA] $H best-step CWA pass4=$BV (gold $GOLD)"
  if check_win "$BV" "$H"; then say "################ WAVE-4 STOP — FOUND WINNER: $H ($BV) $(ts) ################"; exit 0; fi
  say "################ CAND $H DONE $(ts) ################"
done
say "################ WAVE-4 COMPLETE $(ts) — no candidate beat gold ($GOLD) yet ################"
