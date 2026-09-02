#!/bin/bash
# ============================================================================================
# Follow-on to olmo_32b_probe.sh: after the 32B probe finishes (frees GPUs), generate the missing
# OLMo-3-7B traces (gold, base_xor) and Vampire-score the FULL OLMo teacher table:
#   7B: base, +XOR, +coref, +gold      32B: (+coref here; base/+XOR/+gold from olmo32_probe.json)
# 7B base + coref traces already exist in the registry (re-scored here for consistency); 32B coref
# from the local /tmp/olmo32_coref.jsonl (re-scored 68.2% earlier). Writes results/olmo_full_table.json.
# ============================================================================================
set -u
cd /home/ubuntu/hantaoyu/opsd_autoformal
LOG=logs/olmo7b_probe.log
REGMQ=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/olmo3_proverqa_indomain/traces/model_quality
{
echo "[olmo7b] $(date) waiting for 32B probe (olmo32_probe.json == 3 lines)..."
for i in $(seq 1 300); do [ "$(cat results/olmo32_probe.json 2>/dev/null | wc -l)" -ge 3 ] && break; sleep 30; done
echo "[olmo7b] $(date) waiting for GPUs (no 32B gen.py)..."
for i in $(seq 1 60); do ps -eo args | grep -q '[g]en\.py.*Olmo' || break; sleep 20; done
sleep 15
echo "[olmo7b] $(date) generating OLMo-3-7B gold + base_xor (TP1, all 8 GPUs via gen8)"
for PRIV in gold base_xor; do
  echo "[olmo7b] ===== GEN 7b $PRIV $(date) ====="
  GEN_ONLY=1 ICLR_TEACHERS=7b bash run_iclr_olmo.sh "$PRIV" 2>&1 | tail -3
done
echo "[olmo7b] $(date) downloading 7B base + coref traces for re-scoring"
aws s3 cp $REGMQ/olmo3_7b_baseprivilege/traj.jsonl      /tmp/olmo7_base.jsonl  --region eu-south-1 --only-show-errors
aws s3 cp $REGMQ/olmo3_7b_base_corefprivilege/traj.jsonl /tmp/olmo7_coref.jsonl --region eu-south-1 --only-show-errors
echo "[olmo7b] $(date) Vampire-scoring full OLMo teacher table"
VENV=/home/ubuntu/hantaoyu/.venv
FOL_PROVER=./bin/vampire CUDA_VISIBLE_DEVICES="" $VENV/bin/python - <<'PY'
import json, sys, os
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,"core"); sys.path.insert(0,".")
from vamp_pass4 import one
def acc(p):
    rows=[json.loads(l) for l in open(p)]
    with ProcessPoolExecutor(max_workers=128) as ex: res=list(ex.map(one,rows,chunksize=4))
    return round(100*sum(res)/len(res),1), len(rows)
cells={"7b_base":"/tmp/olmo7_base.jsonl","7b_coref":"/tmp/olmo7_coref.jsonl",
       "7b_gold":"results/iclr_olmo/teach_7b_gold.jsonl","7b_xor":"results/iclr_olmo/teach_7b_base_xor.jsonl",
       "32b_coref":"/tmp/olmo32_coref.jsonl"}
out={}
for k,p in cells.items():
    if os.path.exists(p): a,n=acc(p); out[k]={"vamp_acc":a,"n":n}; print(f"[olmo7b] {k}: {a}% (n={n})")
    else: print(f"[olmo7b] MISSING {p}")
json.dump(out, open("results/olmo_full_table.json","w"), indent=1)
PY
echo "[olmo7b] $(date) DONE"
} >> "$LOG" 2>&1
