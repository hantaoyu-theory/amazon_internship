#!/bin/bash
# Pair 6: ProntoQA -> ProofWriter (OPCD). Data ALREADY exists: the ProntoQA-source cells' _pw rollout
# = ProofWriter (verified by difficulty). Score OPEN-WORLD (ProofWriter target). 21 opd cells.
set -u; cd /home/ubuntu/hantaoyu/opsd_autoformal
export FOL_PROVER=./bin/vampire
B=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_prontoqa_indomain; R="--region eu-south-1"
PY=/home/ubuntu/hantaoyu/.venv/bin/python; mkdir -p /tmp/p2pw logs
OUT=results/pronto2pw_scores.txt; : > "$OUT"
ts(){ date -u +%H:%M:%S; }
echo "#### pronto2pw (pair 6) scoring START $(ts) ####" | tee -a "$OUT"
for T in 1.7b 4b 8b; do for PRIV in base gold base_syntax base_xor base_fadrop base_fascope base_coref; do
  c="qwen3_1.7b_seeing_${T}_${PRIV}_opd"
  # find the _pw rollout (ProofWriter) in this cell's eval_rollouts (naming varies -> grep)
  nm=$(aws s3 ls $B/checkpoint/$c/soft/seed1/eval_rollouts/ $R 2>/dev/null | grep -oE 'eval_[a-z0-9_.]+_pw\.jsonl' | head -1)
  [ -z "$nm" ] && { echo "  $c: NO _pw rollout" | tee -a "$OUT"; continue; }
  f=/tmp/p2pw/$c.jsonl
  aws s3 cp $B/checkpoint/$c/soft/seed1/eval_rollouts/$nm $f $R >/dev/null 2>&1
  [ -s "$f" ] || { echo "  $c: pull failed" | tee -a "$OUT"; continue; }
  d=$($PY -c "import json,collections;print(dict(collections.Counter(json.loads(l).get('difficulty') for l in open('$f') if l.strip())))" 2>/dev/null)
  r=$($PY ow_p4.py "$f" 2>/dev/null)
  echo "  $c [$d]: $r" | tee -a "$OUT"
  rm -f "$f"
done; done
echo "#### DONE $(ts) ####" | tee -a "$OUT"
