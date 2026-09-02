#!/bin/bash
# ============================================================================================
# PIVOT 2: after BOTH 3B/8B base_xor cells (sft+opd) ingest, tear down the 3B run, restart the 14B
# server (GPUs 6,7), and launch the 8B/14B base_xor run (served, config-matched to the spine).
# Writes PIVOT_8B_XOR_ACTIVE so the watchdog switches to babysitting the 8B base_xor phase.
# ============================================================================================
set -u
cd /home/ubuntu/hantaoyu/opsd_autoformal
REG=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/ministral3_proverqa_indomain/checkpoint
REGION=eu-south-1
LOG=logs/pivot_8b_xor.log
ing(){ aws s3 ls "$REG/ministral3_3b_seeing_8b_base_xor_$1/soft/seed1/checkpoints/" --recursive --region $REGION 2>/dev/null | grep -q adapter_model; }
{
echo "[pivot8b] $(date) waiting for BOTH 3B base_xor cells (sft+opd) to ingest..."
while ! { ing sft && ing opd; }; do sleep 60; done
echo "[pivot8b] $(date) 3B base_xor done -> tearing down 3B run, freeing GPUs"
pkill -f overnight_3b_xor.sh 2>/dev/null
pkill -f "run_iclr_ministral.sh.3b_bak" 2>/dev/null
sleep 3
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sort -u); do kill "$p" 2>/dev/null; done
sleep 20
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sort -u); do kill -9 "$p" 2>/dev/null; done
sleep 15
echo "[pivot8b] $(date) starting 14B server on GPUs 6,7 (waits until ready)"
bash serve_14b.sh
touch /home/ubuntu/hantaoyu/opsd_autoformal/PIVOT_8B_XOR_ACTIVE
echo "[pivot8b] $(date) launching 8B/14B base_xor (served, config-matched)"
nohup bash overnight_8b_xor.sh >> logs/overnight_8b_xor.master.log 2>&1 &
echo "[pivot8b] launched 8B base_xor PID $! — done"
} >> "$LOG" 2>&1
