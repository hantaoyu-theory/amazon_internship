#!/bin/bash
# inst1 OPSD sweep driver: 1.7b + 4b × {gold,skeleton,vocab} = 6 on-policy cells.
# Apples-to-apples defaults (noclip 1e9, 400 steps, save-50 → 8 ckpts). Ingests each cell.
# HARDENED after a duplicate-driver corruption incident:
#   (1) SINGLETON lockfile guard — refuses to start if another instance is alive (no dup loops).
#   (2) SKIP-IF-DONE — a cell whose registry eval_scores.json already has acc_peak!=null is skipped
#       (idempotent restart: never re-run/rm-rf a completed cell).
cd /home/ubuntu/hantaoyu/opsd_autoformal
export NCCL_IF=enp71s0 HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/hantaoyu/.venv/bin/python3
S3=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_proverqa/checkpoint
REG=registry/qwen3_proverqa/checkpoint

# ---- SINGLETON GUARD: only one OPSD driver may run (flock on a lockfile) ----
LOCK=/tmp/opsd_sweep.lock
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "[opsd-sweep] another OPSD driver holds $LOCK — refusing to start (prevents dup-corruption). exit."
  exit 0
fi
echo "[opsd-sweep] acquired singleton lock (pid $$) $(date +%H:%M:%S)"

# gate: wait until soft-SFT + base done AND no real train/eval proc (tightened pgrep — see incident memory)
echo "[opsd-sweep] gate: waiting for sft+base done and GPUs free..."
for iter in $(seq 1 1440); do
  sft_done=$(grep -c "<<< END" logs/sft_sweep.log 2>/dev/null); sft_done=${sft_done:-0}
  base_done=$(grep -c "ALL BASE DONE" logs/base_watcher.log 2>/dev/null); base_done=${base_done:-0}
  if [ "$sft_done" -ge 6 ] && [ "$base_done" -ge 1 ]; then
    if ! pgrep -f "python3?[^|]*(opsd_train|eval|gen)\.py|accelerate.*launch" >/dev/null 2>&1; then
      echo "[opsd-sweep] gate open — starting OPSD $(date +%H:%M:%S)"; break
    fi
  fi
  sleep 60
done

cell_done(){  # returns 0 if the cell's registry eval_scores already has a non-null acc_peak
  local cfg=$1 f="$REG/$1/eval_scores.json"
  [ -f "$f" ] && $PY -c "import json,sys; sys.exit(0 if json.load(open('$f')).get('acc_peak') is not None else 1)" 2>/dev/null
}

for SZ in 1.7b 4b; do for PRIV in gold skeleton vocab; do
  cfg=qwen3_${SZ}_proverqa_opsd_${PRIV}
  if cell_done "$cfg"; then echo ">>> SKIP $SZ $PRIV (already done: $cfg) $(date +%H:%M:%S)"; continue; fi
  echo ">>> OPSD CELL $SZ $PRIV $(date +%H:%M:%S)"
  bash run_opsd_priv.sh $SZ $PRIV
  rc=$?
  echo "<<< END OPSD $SZ $PRIV rc=$rc $(date +%H:%M:%S)"
  if [ $rc -eq 0 ]; then
    case "$PRIV" in gold) tag=opsd_gold_${SZ};; skeleton) tag=opsd_skel_${SZ};; vocab) tag=opsd_vocab_${SZ};; esac
    echo "[opsd-sweep] ingest $cfg"
    $PY ingest_cell.py --config "$cfg" --tag "$tag" --size "$SZ" --obj opsd --priv "$PRIV" 2>&1 | tail -1
  fi
done; done 2>&1 | tee -a logs/opsd_sweep.log
echo "[opsd-sweep] ALL OPSD DONE $(date +%H:%M:%S)"
