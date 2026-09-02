#!/bin/bash
# WATCHDOG for run_1.7b_base_vocab_tables.sh. Detects the failure modes seen this session and self-heals:
#   (1) orchestrator process died but table not done  -> clean GPUs, relaunch (resumable, skips done cells)
#   (2) STALL: log mtime unchanged for STALL_SEC AND no GPU compute activity -> assume hung; kill tree, relaunch
#   (3) orphaned/colliding GPU procs after a cell (compute-apps present but chain making no progress) -> reap by PID
# It NEVER uses a flaky `pkill` compound; kills by exact compute-app PID + orchestrator/child tree.
# Progress = # cells ingested in the registry (authoritative) OR log growth. Exits when TABLES...DONE or 24/30.
set -u
cd "$(dirname "$0")"
export PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
region=eu-south-1; REG=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_proverqa_newprompt/checkpoint
LOG=logs/tables_1.7b_bv.log; ORCH=run_1.7b_base_vocab_tables.sh
STALL_SEC=1200          # 20 min with no log growth AND no GPU util => hung
CHECK=120               # poll every 2 min
ts(){ date +%H:%M:%S; }

count_done(){ local n=0
  for PRIV in base vocab; do for A in 1.7b 4b 8b 14b 32b; do for col in sft ladder opd; do
    aws s3 ls "$REG/qwen3_1.7b_seeing_${A}_${PRIV}_${col}/soft/seed1/checkpoints/" --recursive --region $region 2>/dev/null|grep -q adapter_model && n=$((n+1))
  done; done; done; echo $n
}
orch_alive(){ ps -eo cmd | grep -q "[b]ash $ORCH"; }
gpu_busy(){ [ "$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | awk '$1>10{c++}END{print c+0}')" -gt 0 ]; }
kill_all(){    # kill orchestrator tree + every GPU compute-app + stray runners, by PID (no pkill-compound)
  for p in $(ps -eo pid,cmd|grep -E "[r]un_1.7b_base_vocab_tables|[r]un_softkl_cell|[r]un_opd_priv"|awk '{print $1}'); do kill -9 $p 2>/dev/null; done
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null|sort -u); do kill -9 $p 2>/dev/null; done
  for p in $(ps -eo pid,cmd|grep -E "[o]psd_train.py|[a]ccelerate launch|/[g]en.py|/[e]val.py"|awk '{print $1}'); do kill -9 $p 2>/dev/null; done
  sleep 8
}
relaunch(){ echo "[wd $(ts)] relaunch (resumable)"; kill_all
  # clear partial shard files that would poison a resume
  rm -f results/ab_opsd/traj_bare_ladder*base_1.7b.sh*.jsonl results/ab_opsd/traj_bare_ladder*vocab_1.7b.sh*.jsonl 2>/dev/null
  nohup bash $ORCH > $LOG 2>&1 &
}

last_prog=$(count_done); last_change=$(date +%s)
echo "[wd $(ts)] start; cells done=$last_prog/30"
while true; do
  sleep $CHECK
  # done?
  if grep -q "TABLES_1.7B_BASE_VOCAB_DONE" $LOG 2>/dev/null || [ "$(count_done)" -ge 30 ]; then
    echo "[wd $(ts)] COMPLETE ($(count_done)/30)"; break; fi
  now=$(date +%s); cur=$(count_done); lm=$(stat -c %Y $LOG 2>/dev/null||echo 0); age=$((now-lm))
  # progress advanced (a cell ingested) OR log grew recently -> healthy, reset stall timer
  if [ "$cur" -gt "$last_prog" ] || [ "$age" -lt 300 ]; then last_prog=$cur; last_change=$now
  else
    stalled=$((now-last_change))
    if ! orch_alive; then echo "[wd $(ts)] orchestrator DEAD, $cur/30 done -> relaunch"; relaunch; last_change=$(date +%s)
    elif [ "$stalled" -ge "$STALL_SEC" ] && ! gpu_busy; then
      echo "[wd $(ts)] STALL ${stalled}s no-progress+idle-GPU (log age ${age}s) -> kill+relaunch"; relaunch; last_change=$(date +%s)
    else echo "[wd $(ts)] $cur/30, log age ${age}s, orch alive, gpu $(gpu_busy&&echo busy||echo idle) — waiting"; fi
  fi
done
echo "WATCHDOG_DONE $(ts)"
