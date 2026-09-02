#!/bin/bash
# Ministral 3B SELF-distillation (3B teacher = 3B student), PROVERQA-native, CD only: base / +coref / gold.
# Same canonical config; self-distill colocates (no separate teacher). Cells: ministral3_3b_seeing_3b_<priv>_sft.
set -u
cd "$(dirname "$0")"
export ICLR_TEACHERS=3b ICLR_METHODS=sft
ts(){ date -u +%H:%M:%S; }
for PRIV in base base_coref gold; do
  echo "################ PQ-3B-SELF CD  priv=$PRIV  START $(ts) ################"
  bash run_iclr_ministral_3b14b.sh "$PRIV" || echo "!!!! $PRIV returned nonzero $(ts)"
done
echo "################ ALL PQ-3B-SELF CD CELLS DONE $(ts) ################"
