#!/bin/bash
# Queue inst3's job (FOLIO sft-vocab x {1.7b,4b}) on THIS box, to start once the currently-running
# opd-gold job finishes (inst3 temporarily down). Polls the opd-gold wrapper pid, then launches.
#   Usage: nohup bash queue_sft_vocab.sh <opd_gold_pid> > logs/folio_sft_vocab_queued.log 2>&1 &
cd "$(dirname "$0")"
WAITPID="${1:?need the opd-gold wrapper pid to wait on}"
echo "[queue] waiting for opd-gold pid $WAITPID to finish before starting sft-vocab... $(date)"
while kill -0 "$WAITPID" 2>/dev/null; do sleep 60; done
echo "[queue] opd-gold (pid $WAITPID) finished — starting sft-vocab x {1.7b,4b} $(date)"
for T in 1.7b 4b; do
  echo "[queue] === sft-vocab teacher=$T $(date) ==="
  FOLIO_PRIVS=vocab FOLIO_METHODS=sft bash run_iclr_table_folio.sh "$T"
done
echo "[queue] sft-vocab COMPLETE $(date)"
