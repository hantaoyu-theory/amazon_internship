#!/bin/bash
# Autonomous ProntoQA instruction search (Qwen, 8B teacher, CD only). For each candidate hint:
#   gen 8B teacher trace -> GATE on trace quality -> CD-train 1.7B student -> eval -> vampire-CWA score.
# Goal: beat 8B CD gold (CWA avg@8=95.1 / pass4=84.2). base=90.9/77.3. CD is the proxy for OPCD.
set -u; cd /home/ubuntu/hantaoyu/opsd_autoformal
export BARE_STMT=1 PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf PYTHONUNBUFFERED=1
PY=/home/ubuntu/hantaoyu/.venv/bin/python3
AB=results/iclr_pronto_think; mkdir -p "$AB" logs
CANDS="base_symcopy base_chain base_complete"
GATE=80
SUM=$AB/search_summary.txt; : > "$SUM"
ts(){ date -u +%H:%M:%S; }
say(){ echo "$@" | tee -a "$SUM"; }

trace_stats(){ $PY - "$1" <<'PYEOF'
import json,sys
rows=[json.loads(l) for l in open(sys.argv[1])]; n=len(rows)
acc=sum(1 for r in rows if r.get('answer_correct'))/n*100
nofol=sum(1 for r in rows if '```fol' not in r.get('full_text',''))/n*100
print(f"{acc:.1f} {nofol:.1f}")
PYEOF
}
peak_step(){ $PY - "$1" "$2" <<'PYEOF'
import json,glob,re,sys
tag,ab=sys.argv[1],sys.argv[2]; acc={}
for f in glob.glob(f"{ab}/eval_{tag}_s*.json"):
    st=int(re.search(r'_s(\d+)\.json$',f).group(1)); acc[st]=json.load(open(f))["answer_correct_mean"]
print(max(acc,key=lambda s:acc[s]) if acc else "")
PYEOF
}

say "=== ProntoQA instruction search (8B teacher, CD) — target: beat gold CWA 95.1/84.2; base 90.9/77.3 ==="
for H in $CANDS; do
  say "################ CANDIDATE $H  START $(ts) ################"
  TJ=$AB/teach_8b_$H.jsonl
  if [ ! -s "$TJ" ] || [ "$(wc -l <"$TJ")" -lt 1200 ]; then
    say "  [gen] $H 8B teacher trace on ProntoQA-train $(ts)"
    pids=()
    for i in $(seq 0 7); do
      CUDA_VISIBLE_DEVICES=$i $PY gen.py --model Qwen/Qwen3-8B --data data/prontoqa_train.json --n 1200 \
        --shard $i/8 --seed $i --max-new 8192 --temperature 0.7 --tp 1 --gpu-mem 0.85 \
        --hint "$H" --out "${TJ%.jsonl}.shard$i.jsonl" > "logs/gen_pronto_${H}_8b.shard$i.log" 2>&1 & pids+=($!)
    done
    rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
    { [ $rc = 0 ] && cat "${TJ%.jsonl}".shard*.jsonl > "$TJ" && rm -f "${TJ%.jsonl}".shard*.jsonl; } || { say "  GEN FAIL $H — skip"; continue; }
  fi
  read ACC NOFOL < <(trace_stats "$TJ")
  say "  [trace] $H  acc=$ACC%  no-fol-block=$NOFOL%"
  if ! $PY -c "import sys; sys.exit(0 if float('$ACC')>=$GATE else 1)"; then
    say "  SKIP $H — trace acc $ACC < gate $GATE (instruction cripples the teacher; not worth training)"; continue
  fi
  say "  [train+eval] CD $H (8B teacher) $(ts)"
  ICLR_TEACHERS=8b ICLR_METHODS=sft bash run_qwen_pronto_think.sh "$H" > "logs/run_pronto_$H.log" 2>&1 || say "  [run $H nonzero]"
  TAG=iclr_${H}_sft_8b
  PEAK=$(peak_step "$TAG" "$AB")
  RJ=$AB/eval_${TAG}_s${PEAK}.jsonl
  if [ -s "$RJ" ]; then
    say "  [CWA] $H peak s$PEAK: $(FOL_PROVER=./bin/vampire $PY cwa_p4.py "$RJ")"
  else
    say "  [CWA] $H — peak rollout missing ($RJ); see logs/run_pronto_$H.log"
  fi
  say "################ CANDIDATE $H  DONE $(ts) ################"
done
say "################ SEARCH COMPLETE $(ts) ################"
