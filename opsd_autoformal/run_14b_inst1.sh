#!/bin/bash
# inst1: 14B-teacher SFT + DPS(ladder) cells, current ICLR config (byte-identical to run_iclr_table.sh).
# gold -> {gold_sft, gold_ladder} ; base -> {base_sft, base_ladder}. OPD cells are inst2/inst3's.
# Sequential: each cell uses all 8 GPUs (gen8 + 8-proc train), so privileges cannot overlap.
# Prereq: /home/ubuntu/hantaoyu/.venv -> byte-matched opsd env (torch2.6/vllm0.8.4/trl0.26/tf4.56.2).
set -u
cd /home/ubuntu/hantaoyu/opsd_autoformal
# inst1 p5: NVLS (NVLink-SHARP multicast) is broken on this instance's driver — cuMulticast* returns
# "invalid argument", crashing DeepSpeed's first NCCL broadcast. Disabling NVLS falls back to standard
# NVLink transport: numerics-identical (collective results unchanged), only the algorithm differs.
export NCCL_NVLS_ENABLE=0
export ICLR_TEACHERS=14b ICLR_METHODS="sft ladder"
for PRIV in gold base; do
  echo "########## 14B $PRIV (sft+ladder) START $(date +%F_%H:%M:%S) ##########"
  ./run_iclr_table.sh "$PRIV" 2>&1 | tee "logs/14b_inst1_${PRIV}.log"
  echo "########## 14B $PRIV DONE $(date +%F_%H:%M:%S) ##########"
done
echo "########## 14B inst1 ALL DONE $(date +%F_%H:%M:%S) ##########"
