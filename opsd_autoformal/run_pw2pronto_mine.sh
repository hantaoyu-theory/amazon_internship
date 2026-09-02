#!/bin/bash
# inst1 share of ProofWriter->ProntoQA (pair 4): 4B + 8B teachers, OPD only (14 cells).
# Stage A dl peak adapters -> Stage B eval on ProntoQA (8192, temp0.7, 8-sample, enforce-eager, 8-GPU) ->
# Stage C CWA-score each cell (ProntoQA target = closed-world). Matches the pq2pronto (block-3) protocol.
set -u; cd /home/ubuntu/hantaoyu/opsd_autoformal
export TEACHERS="4b 8b" METHODS="opd"
export FOL_PROVER=./bin/vampire
PY=/home/ubuntu/hantaoyu/.venv/bin/python
ts(){ date -u +%H:%M:%S; }
echo "#### pw2pronto MINE (4b+8b opd, 14 cells) START $(ts) ####"
echo "#### Stage A: download peak adapters $(ts)"
bash dl_pw2pronto.sh
echo "#### Stage B: eval on ProntoQA (8-GPU) $(ts)"
bash eval_pw2pronto.sh
echo "#### Stage C: CWA score $(ts)"
for T in 4b 8b; do for PRIV in base gold base_syntax base_xor base_fadrop base_fascope base_coref; do
  c="qwen3_1.7b_seeing_${T}_${PRIV}_opd"; f="results/eval_pw2pronto_${c}.jsonl"
  [ -s "$f" ] && [ "$(wc -l <"$f")" = "2400" ] || { echo "  MISSING/incomplete $c"; continue; }
  r=$($PY cwa_p4.py "$f" 2>/dev/null)
  echo "  $c: $r"
done; done
echo "#### pw2pronto MINE DONE $(ts) ####"
