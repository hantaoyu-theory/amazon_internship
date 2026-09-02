#!/bin/bash
# Queue FOLIO base-privilege SFT ladder (no-gold distillation) on THIS box after the current job frees GPUs.
# base_sft x {1.7b,4b,8b}. Same run_iclr_table_folio.sh + config as gold/vocab cells -> comparable.
# base+1.7b-self auto-gets --teacher-temperature 1.0 (degenerate corner, handled in the runner).
#   Usage: nohup bash queue_base_sft.sh <pid_to_wait_on> > logs/folio_base_sft_queued.log 2>&1 &
cd "$(dirname "$0")"
WAITPID="${1:-}"
if [ -n "$WAITPID" ]; then
  echo "[queue] waiting for pid $WAITPID to finish before FOLIO base_sft ladder... $(date)"
  while kill -0 "$WAITPID" 2>/dev/null; do sleep 60; done
fi
echo "[queue] launching FOLIO base_sft {1.7b,4b,8b} $(date)"
for T in 1.7b 4b 8b; do
  echo "[queue] === base_sft teacher=$T $(date) ==="
  FOLIO_PRIVS=base FOLIO_METHODS=sft bash run_iclr_table_folio.sh "$T"
done
echo "[queue] base_sft ladder COMPLETE $(date)"
