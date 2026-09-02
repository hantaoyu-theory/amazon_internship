#!/bin/bash
# Re-score OLMo-3-7B CD students (base / base_coref / gold, 32B teacher) uniformly from full_text.
# ProntoQA=CWA (cwa_p4), ProofWriter+in-domain ProverQA=open-world (ow_p4). CPU/Vampire only.
set -u; cd /home/ubuntu/hantaoyu/opsd_autoformal
export FOL_PROVER=./bin/vampire
N=$(nproc); export W=$(( N>96 ? 96 : N ))
PY=/home/ubuntu/hantaoyu/.venv/bin/python3
D=results/iclr_olmo; OUT=results/olmo_coref_rescore.txt; mkdir -p logs
: > "$OUT"; : > logs/rescore_err.log
ts(){ date -u +%H:%M:%S; }
say(){ echo "$@" | tee -a "$OUT"; }
say "### OLMo CD re-score START $(ts)  (W=$W) ###"

say "== ProntoQA OOD (CWA: Unknown/None=>False) =="
for P in base base_coref gold; do
  R=$($PY cwa_p4.py "$D/eval_olmo_${P}_sft_32b_pronto.jsonl" 2>>logs/rescore_err.log)
  say "  pronto  $P : $R"
done
say "== ProofWriter OOD (open-world) =="
for P in base base_coref gold; do
  R=$($PY ow_p4.py "$D/eval_olmo_${P}_sft_32b_pw.jsonl" 2>>logs/rescore_err.log)
  say "  pw      $P : $R"
done
say "== in-domain ProverQA (open-world), per step =="
for P in base base_coref gold; do
  for f in "$D"/eval_olmo_${P}_sft_32b_s*.jsonl; do
    [ -s "$f" ] || continue
    st=$(echo "$f" | grep -oE 's[0-9]+')
    R=$($PY ow_p4.py "$f" 2>>logs/rescore_err.log)
    say "  indom   $P $st : $R"
  done
done
say "### DONE $(ts) ###"
