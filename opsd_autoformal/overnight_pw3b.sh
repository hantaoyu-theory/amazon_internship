#!/bin/bash
# Ministral 3B student / 8B teacher, PROOFWRITER-native, CD only, 3 privileges: base vs +forall-drop vs gold.
# Matches the canonical config (BARE_STMT=1, 8192, temp0.7, 8-sample, 400-step/save-50, forward-KL beta0,
# LoRA q/k/v/o/gate/up/down, --no-gold-filter, DDP + NCCL_NET_PLUGIN=none). Each PRIV: STAGE-0 8B-teacher
# traces on PW-train -> CD train 3B -> eval (PW-300 in-domain + ProverQA/ProntoQA OOD) -> ingest.
set -u
cd "$(dirname "$0")"
export ICLR_TEACHERS=8b ICLR_METHODS=sft
ts(){ date -u +%H:%M:%S; }
for PRIV in base base_fadrop gold; do
  echo "################ PW-3B/8B CD  priv=$PRIV  START $(ts) ################"
  bash run_ministral_pw_3b8b.sh "$PRIV" || echo "!!!! $PRIV returned nonzero $(ts)"
done
echo "################ ALL PW-3B/8B CD CELLS DONE $(ts) ################"
