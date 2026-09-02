#!/bin/bash
# ============================================================================================
# PIVOT: finish the 8B/14B base CD (base_sft) cell, then tear down the 8B run + 14B server and
# launch the 3B/8B base_xor run (faster regime, colocated 8B teacher). Honors "finish the running
# cell then move back to 3B for faster results". Writes PIVOT_3B_ACTIVE so the watchdog only starts
# babysitting the 3B run AFTER this pivot has fired (prevents a premature 3B launch colliding with
# the still-running 8B base CD).
# ============================================================================================
set -u
cd /home/ubuntu/hantaoyu/opsd_autoformal
REG=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/ministral3_proverqa_indomain/checkpoint
REGION=eu-south-1
LOG=logs/pivot_3b.log
ing(){ aws s3 ls "$REG/ministral3_8b_seeing_14b_base_sft/soft/seed1/checkpoints/" --recursive --region $REGION 2>/dev/null | grep -q adapter_model; }
{
echo "[pivot] $(date) waiting up to 75min for 8B base CD (base_sft) to ingest (5/6)..."
for i in $(seq 1 75); do ing && { echo "[pivot] base CD ingested after ~${i}min"; break; }; sleep 60; done
ing || echo "[pivot] WARN: base CD not ingested after 75min — pivoting anyway"

echo "[pivot] $(date) tearing down 8B run + 14B server, freeing all 8 GPUs"
pkill -f overnight_ministral.sh 2>/dev/null
pkill -f "run_iclr_ministral.sh "  2>/dev/null      # trailing space -> matches the 8B runner, NOT .3b_bak
sleep 3
# kill every GPU compute-app: 8B training/eval on 0-5 AND the 14B server on 6,7
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sort -u); do kill "$p" 2>/dev/null; done
sleep 20
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sort -u); do kill -9 "$p" 2>/dev/null; done
sleep 15
echo "[pivot] $(date) free GPU mem:"; nvidia-smi --query-gpu=index,memory.free --format=csv,noheader

touch /home/ubuntu/hantaoyu/opsd_autoformal/PIVOT_3B_ACTIVE   # tell the watchdog the 3B phase is live
echo "[pivot] $(date) launching 3B/8B base_xor (colocated, 8-way)"
nohup bash overnight_3b_xor.sh >> logs/overnight_3b_xor.master.log 2>&1 &
echo "[pivot] launched 3B base_xor PID $! — done"
} >> "$LOG" 2>&1
