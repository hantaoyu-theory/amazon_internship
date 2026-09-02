#!/bin/bash
# inst1 LADDER driver: 1.7b + 4b × {soft-SFT ladder, OPSD ladder}. Teacher conditions on the +1-size
# author's gold trace (1.7b<-4b, 4b<-8b; pulled from S3 registry by the runner). All-1200 (tier-1 fix).
# Waits for the OPSD sweep to finish (GPU-serialized). Hardened like the OPSD driver:
#   flock singleton guard (no dup loops) + skip-if-done (idempotent restart).
cd /home/ubuntu/hantaoyu/opsd_autoformal
export NCCL_IF=enp71s0 HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/hantaoyu/.venv/bin/python3
REG=registry/qwen3_proverqa/checkpoint

LOCK=/tmp/ladder_sweep.lock; exec 9>"$LOCK"
if ! flock -n 9; then echo "[ladder-sweep] another ladder driver holds $LOCK — exit."; exit 0; fi
echo "[ladder-sweep] acquired singleton lock (pid $$) $(date +%H:%M:%S)"

echo "[ladder-sweep] waiting for OPSD sweep to finish before starting ladder..."
for iter in $(seq 1 2880); do   # up to 48h
  opsd_done=$(grep -c "ALL OPSD DONE" logs/opsd_sweep.log 2>/dev/null); opsd_done=${opsd_done:-0}
  if [ "$opsd_done" -ge 1 ]; then
    if ! pgrep -f "python3?[^|]*(opsd_train|eval|gen)\.py|accelerate.*launch" >/dev/null 2>&1; then
      echo "[ladder-sweep] OPSD done, GPUs free — starting ladder $(date +%H:%M:%S)"; break
    fi
  fi
  sleep 60
done

cell_done(){ local f="$REG/$1/eval_scores.json"; [ -f "$f" ] && $PY -c "import json,sys;sys.exit(0 if json.load(open('$f')).get('acc_peak') is not None else 1)" 2>/dev/null; }

# soft-SFT ladder (off-policy) uses run_selfdistill_priv.sh; OPSD ladder (on-policy) uses run_opsd_priv.sh.
for SZ in 1.7b 4b; do
  # --- soft-SFT ladder ---
  cfg=qwen3_${SZ}_proverqa_softsft_ladder
  if cell_done "$cfg"; then echo ">>> SKIP softsft ladder $SZ (done)"; else
    echo ">>> LADDER CELL softsft $SZ $(date +%H:%M:%S)"
    bash run_selfdistill_priv.sh $SZ ladder; rc=$?
    echo "<<< END LADDER softsft $SZ rc=$rc $(date +%H:%M:%S)"
    [ $rc -eq 0 ] && $PY ingest_cell.py --config "$cfg" --tag "sd_ladder_${SZ}" --size "$SZ" --obj softsft --priv ladder 2>&1 | tail -1
  fi
  # --- OPSD ladder (on-policy tier-1) ---
  cfg=qwen3_${SZ}_proverqa_opsd_ladder
  if cell_done "$cfg"; then echo ">>> SKIP opsd ladder $SZ (done)"; else
    echo ">>> LADDER CELL opsd $SZ $(date +%H:%M:%S)"
    bash run_opsd_priv.sh $SZ ladder; rc=$?
    echo "<<< END LADDER opsd $SZ rc=$rc $(date +%H:%M:%S)"
    [ $rc -eq 0 ] && $PY ingest_cell.py --config "$cfg" --tag "opsd_ladder_${SZ}" --size "$SZ" --obj opsd --priv ladder 2>&1 | tail -1
  fi
done 2>&1 | tee -a logs/ladder_sweep.log
echo "[ladder-sweep] ALL LADDER DONE $(date +%H:%M:%S)"
