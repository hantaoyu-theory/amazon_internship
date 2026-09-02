#!/bin/bash
# ==========================================================================================
# Claim-4 XOR-TRANSLATION-HINT experiment on inst1 (idle 8xGPU). ProverQA FOL task (with solver).
# Targets the ACTUAL dominant error (XOR->OR) instead of vocab/coref (shown not to be the problem).
#   gold_xor : gold FOL + "You should translate XOR relationship into ⊕."  (XOR hint on top of gold)
#   base_xor : bare NL   + the same one line, NO gold/vocab                 (XOR rule as SOLE privilege)
# teacher {1.7b,4b} x method {sft,opd} = 8 cells. Compare gold_xor vs gold and base_xor vs base
# (already in the registry) to see if the XOR hint helps, and whether it helps SFT vs OPD differently.
# Same protocol as the main ICLR ProverQA table (run_iclr_table.sh), registry qwen3_proverqa_newprompt.
# ==========================================================================================
set -u
cd "$(dirname "$0")"
export NCCL_NVLS_ENABLE=0          # inst1 p5 broken-NVLS fix (numerics-neutral 8-way broadcast)
export ICLR_TEACHERS="1.7b 4b"
export ICLR_METHODS="sft opd"      # no ladder -> STAGE-1 DPS skipped
echo "############ XOR-hint experiment (gold_xor + base_xor)  teachers={$ICLR_TEACHERS} methods={$ICLR_METHODS}  $(date +%H:%M:%S) ############"
for PRIV in gold_xor base_xor; do
  echo "########## privilege=$PRIV $(date +%H:%M:%S) ##########"
  ./run_iclr_table.sh "$PRIV" || echo "  [privilege $PRIV returned nonzero]"
done
echo "############ XOR-hint experiment COMPLETE $(date +%H:%M:%S) ############"
