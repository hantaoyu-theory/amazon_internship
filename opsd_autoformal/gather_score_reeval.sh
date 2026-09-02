#!/bin/bash
# Coordinator step: pull ALL sharded ProntoQA-16384 rollouts from S3 and CWA-score them centrally.
# Run once all 52 rollouts are on S3 (aws s3 ls reeval16k_pronto/roll | wc -l >= 52).
set -u; cd "$(dirname "$0")"
OUT=/opt/dlami/nvme/reeval16k; mkdir -p $OUT/roll
ROLLS3=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/reeval16k_pronto/roll
aws s3 sync $ROLLS3/ $OUT/roll/ --region eu-south-1 --only-show-errors
echo "gathered $(ls $OUT/roll/*.jsonl 2>/dev/null | wc -l) rollouts"
FOL_PROVER=./bin/vampire CUDA_VISIBLE_DEVICES="" /home/ubuntu/hantaoyu/.venv/bin/python cwa_score_reeval.py
