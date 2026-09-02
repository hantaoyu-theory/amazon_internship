#!/bin/bash
# inst1: ProofWriter-native 14B-teacher row — ALL 6 cells (gold/base × sft/ladder/opd) in one invocation.
# Byte-identical config to run_iclr_table_pw.sh 1.7b/4b/8b (verified vs 8b_gold_sft recipe).
# inst1 p5: NVLS multicast is broken -> NCCL_NVLS_ENABLE=0 (numerics-neutral fallback).
# Resumable: run_iclr_table_pw.sh's done_cell skips any 14b PW cell already ingested; traces reused.
set -u
cd /home/ubuntu/hantaoyu/opsd_autoformal
export NCCL_NVLS_ENABLE=0
echo "########## PW 14B (6 cells: gold/base × sft/ladder/opd) START $(date +%F_%H:%M:%S) ##########"
./run_iclr_table_pw.sh 14b 2>&1 | tee logs/14b_pw_inst1.log
echo "########## PW 14B DONE $(date +%F_%H:%M:%S) ##########"
