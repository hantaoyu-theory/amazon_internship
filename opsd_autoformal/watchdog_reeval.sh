#!/bin/bash
# =============================================================================================
# WATCHDOG for the DISTRIBUTED ProntoQA-16384 re-eval (reeval_pronto16k.sh).
#
#   nohup bash watchdog_reeval.sh > logs/wd_reeval.log 2>&1 &      # runs on THIS box (coordinator)
#
# The re-eval is sharded across 3 boxes; each uploads its rollouts to a shared S3 dir. This watchdog:
#   1. keeps THIS box's shard-0 driver alive (relaunch if it died with shard-0 cells still missing),
#   2. polls the shared S3 rollout dir, and
#   3. when ALL manifest cells are present on S3, runs gather_score_reeval.sh -> central CWA scores,
#      prints the summary, and exits.
# It never touches inst2/inst3's processes — only their S3 uploads, which it counts.
#
# Eval-only: no training, no NCCL/OOM machinery. Safe by the same rules as watchdog_iclr.sh:
#   * flock singleton; kills by EXACT pid only; process match requires a python interp before eval.py
#     (`python3?[^|]*eval\.py`) so the watchdog's own grep can't self-match and deadlock the gate.
# =============================================================================================
set -u
cd "$(dirname "$0")"
exec 9>/tmp/wd_reeval.lock; flock -n 9 || { echo "another reeval watchdog already running; exit"; exit 0; }

export PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
REGION=eu-south-1
ROLLS3=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/reeval16k_pronto/roll
MANIFEST=results/reeval_manifest.json
SHARD_ID=0; SHARD_N=3
CHECK=180; COOLDOWN=1200; MAX_RELAUNCH=6
relaunches=0; last_relaunch=0
ts(){ date +%H:%M:%S; }
say(){ echo "[wd-reeval $(ts)] $*"; }

# every cell name in the manifest, and this box's shard-0 subset
all_cells(){ python3 -c "import json;[print(x['cell']) for x in json.load(open('$MANIFEST'))]"; }
shard0_cells(){ python3 -c "import json;m=json.load(open('$MANIFEST'));[print(x['cell']) for i,x in enumerate(m) if i%$SHARD_N==$SHARD_ID]"; }
NCELLS=$(all_cells | wc -l)

# rollout names currently on shared S3 (basename without prefix)
s3_have(){ aws s3 ls "$ROLLS3/" --region $REGION 2>/dev/null | awk '{print $4}' | sed 's/^eval_reeval16k_//;s/\.jsonl$//'; }
count_s3(){ s3_have | grep -c . ; }

driver_alive(){ ps -eo cmd 2>/dev/null | grep -qE "[b]ash .*reeval_pronto16k\.sh"; }
eval_running(){ ps -eo cmd 2>/dev/null | grep -qE "python3?[^|]*eval\.py.*reeval16k"; }
gpu_busy(){ [ "$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | awk '$1>10{c++}END{print c+0}')" -gt 0 ]; }

# shard-0 cells that are NOT yet on S3
shard0_missing(){ local have; have=$(s3_have); comm -23 <(shard0_cells | sort -u) <(echo "$have" | sort -u); }

relaunch_shard0(){ local now; now=$(date +%s)
  if [ "$last_relaunch" -ne 0 ] && [ $((now-last_relaunch)) -lt $COOLDOWN ]; then
    say "relaunch suppressed (cooldown $(((COOLDOWN-(now-last_relaunch))/60))m left)"; return 0; fi
  if [ "$relaunches" -ge "$MAX_RELAUNCH" ]; then
    say "hit MAX_RELAUNCH=$MAX_RELAUNCH — shard-0 still missing: $(shard0_missing | tr '\n' ' '). HUMAN NEEDED."; return 0; fi
  relaunches=$((relaunches+1)); last_relaunch=$now
  say "RELAUNCH #$relaunches shard-0 (relaunch-safe: skips cells already on S3)"
  SHARD_ID=$SHARD_ID SHARD_N=$SHARD_N nohup bash reeval_pronto16k.sh > logs/reeval_launch_sh0.out 2>&1 &
  sleep 30
}

say "=========================================================="
say "WATCHDOG START — distributed ProntoQA-16384 re-eval"
say "manifest cells=$NCELLS  shard-0 cells=$(shard0_cells | wc -l)  on-S3 now=$(count_s3)"
say "done = all $NCELLS on $ROLLS3 -> gather_score_reeval.sh (central CWA)"
say "=========================================================="

while true; do
  sleep $CHECK
  have=$(count_s3)

  # ---- DONE: every manifest cell present on shared S3 ----
  if [ "$have" -ge "$NCELLS" ]; then
    missing_all=$(comm -23 <(all_cells | sort -u) <(s3_have | sort -u))
    if [ -z "$missing_all" ]; then
      say "ALL $NCELLS rollouts on S3 — running central CWA scoring"
      bash gather_score_reeval.sh 2>&1 | tee -a logs/wd_reeval_score.log
      say "SCORED -> results/reeval16k_pronto_scores.json"
      break
    fi
  fi

  # ---- keep THIS box's shard-0 alive ----
  s0miss=$(shard0_missing | grep -c .)
  if [ "$s0miss" -gt 0 ] && ! driver_alive; then
    say "shard-0 driver DEAD with $s0miss cell(s) still missing: $(shard0_missing | tr '\n' ' ')"
    relaunch_shard0
    continue
  fi

  say "ok: on-S3 $have/$NCELLS | shard-0 missing $s0miss | driver $(driver_alive && echo alive || echo done) | eval $(eval_running && echo running || echo idle) | gpu $(gpu_busy && echo busy || echo idle) | relaunches=$relaunches"
done

say "WATCHDOG DONE — $(count_s3)/$NCELLS rollouts scored, $relaunches relaunches"
