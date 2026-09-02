#!/bin/bash
# base_complete grid — inst1 share: 4B CD, 4B OPCD, 8B OPCD (8B CD done=81.4; inst3 does 1.7B CD+OPCD).
# Each cell: in-domain ProntoQA + OOD ProverQA(tag pw) + ProofWriter(tag folio). Ingests to qwen3_prontoqa_indomain.
set -u; cd /home/ubuntu/hantaoyu/opsd_autoformal
ts(){ date -u +%H:%M:%S; }
for spec in "4b:sft" "4b:opd" "8b:opd"; do
  T=${spec%%:*}; M=${spec#*:}
  echo "################ base_complete $T $M START $(ts) ################"
  ICLR_TEACHERS=$T ICLR_METHODS=$M bash run_qwen_pronto_think.sh base_complete || echo "!! $T $M nonzero"
done
echo "################ inst1 base_complete grid DONE $(ts) ################"
# CWA in-domain pass4 per cell (best-step)
AB=results/iclr_pronto_think; PY=/home/ubuntu/hantaoyu/.venv/bin/python3
for spec in "4b:sft" "4b:opd" "8b:opd" "8b:sft"; do
  T=${spec%%:*}; M=${spec#*:}; tag=iclr_base_complete_${M}_${T}; best=-1
  for rj in $AB/eval_${tag}_s*.jsonl; do [ -s "$rj" ] || continue
    p=$(FOL_PROVER=./bin/vampire $PY cwa_p4.py "$rj" 2>/dev/null | grep -oE "pass4=[0-9.]+" | cut -d= -f2)
    [ -n "$p" ] && awk "BEGIN{exit !($p>$best)}" && best=$p; done
  echo "  base_complete $T $M: in-domain CWA pass4(best-step)=$best"
done
