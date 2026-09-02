#!/bin/bash
# ============================================================================================
# Probe OLMo-3-32B teacher trace accuracy under base / base_xor / gold privileges.
# Waits for the ProverQA->ProntoQA eval campaign GPUs to free, then GEN_ONLY-generates each 32B
# trace (direct TP2 via run_iclr_olmo.sh gen8), then Vampire-scores each from full_text.
# Output: logs/olmo32_probe.log  +  results/olmo32_probe.json
# ============================================================================================
set -u
cd /home/ubuntu/hantaoyu/opsd_autoformal
LOG=logs/olmo32_probe.log
{
echo "[olmo32] $(date) waiting for eval-campaign GPUs to free (no eval.py procs)..."
for i in $(seq 1 240); do pgrep -f 'eval\.py' >/dev/null 2>&1 || break; sleep 30; done
sleep 20
echo "[olmo32] $(date) GPUs free -> generating 3 OLMo-3-32B traces"
for PRIV in base base_xor gold; do
  echo "[olmo32] ===== GEN $PRIV $(date) ====="
  GEN_ONLY=1 ICLR_TEACHERS=32b bash run_iclr_olmo.sh "$PRIV" 2>&1 | tail -4
done
echo "[olmo32] $(date) gens done -> Vampire scoring (CPU)"
VENV=/home/ubuntu/hantaoyu/.venv
: > results/olmo32_probe.json
for PRIV in base base_xor gold; do
  f=results/iclr_olmo/teach_32b_${PRIV}.jsonl
  [ -s "$f" ] || { echo "[olmo32] MISSING $f"; continue; }
  FOL_PROVER=./bin/vampire CUDA_VISIBLE_DEVICES="" $VENV/bin/python - "$f" "$PRIV" <<'PY'
import json, sys
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, "core"); sys.path.insert(0, ".")
from vamp_pass4 import one
rows=[json.loads(l) for l in open(sys.argv[1])]
with ProcessPoolExecutor(max_workers=128) as ex:
    res=list(ex.map(one, rows, chunksize=4))
acc=100*sum(res)/len(res)
print(f"[olmo32] {sys.argv[2]}: 32B trace acc = {acc:.1f}%  (n={len(rows)})")
open("results/olmo32_probe.json","a").write(json.dumps({"priv":sys.argv[2],"vamp_acc":round(acc,1),"n":len(rows)})+"\n")
PY
done
echo "[olmo32] $(date) DONE"
} >> "$LOG" 2>&1
