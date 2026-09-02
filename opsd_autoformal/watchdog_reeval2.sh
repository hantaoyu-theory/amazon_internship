#!/bin/bash
# WATCHDOG for the COLLIDED-CELL fix phase (reeval_collided16k.sh). Supersedes watchdog_reeval.sh, whose
# "52 distinct filenames" trigger can never fire (collisions cap it at 40). Completion here = all 52
# manifest entries RESOLVE to an S3 file, using the same freq-based naming as the scorer: a collided cell
# (name appears in both regs) resolves to eval_reeval16k_<kind>_<cell>.jsonl; a unique cell to the plain
# name. When all 52 resolve -> gather_score_reeval.sh (central CWA) -> results/reeval16k_pronto_scores.json.
# Also relaunches THIS box's collided shard (idx%3==0) if it dies with cells still missing. Never touches
# other boxes. Safe: flock singleton; driver match requires a bash before the script name (no self-match).
set -u; cd "$(dirname "$0")"
exec 9>/tmp/wd_reeval2.lock; flock -n 9 || { echo "another wd2 running; exit"; exit 0; }
export PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
REGION=eu-south-1
ROLLS3=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/reeval16k_pronto/roll
FULL=results/reeval_manifest.json; COLL=results/reeval_manifest_collided.json
SHARD_ID=0; SHARD_N=3; CHECK=180; COOLDOWN=1200; MAX_RELAUNCH=6
relaunches=0; last_relaunch=0
ts(){ date +%H:%M:%S; }; say(){ echo "[wd2 $(ts)] $*"; }
# standalone resolver (does its own aws s3 ls; no pipe/heredoc stdin conflict — that bug returned 0/52)
status(){ python3 reeval_resolve.py status; }
coll_missing(){ python3 reeval_resolve.py collided-missing $SHARD_ID $SHARD_N; }
driver_alive(){ ps -eo cmd 2>/dev/null | grep -qE "[b]ash .*reeval_collided16k\.sh"; }
gpu_busy(){ [ "$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | awk '$1>10{c++}END{print c+0}')" -gt 0 ]; }
relaunch(){ local now; now=$(date +%s)
  if [ "$last_relaunch" -ne 0 ] && [ $((now-last_relaunch)) -lt $COOLDOWN ]; then say "relaunch cooldown"; return 0; fi
  if [ "$relaunches" -ge "$MAX_RELAUNCH" ]; then say "MAX_RELAUNCH — HUMAN NEEDED"; return 0; fi
  relaunches=$((relaunches+1)); last_relaunch=$now
  say "RELAUNCH #$relaunches this-box collided shard"
  SHARD_ID=$SHARD_ID SHARD_N=$SHARD_N nohup bash reeval_collided16k.sh > logs/reeval_collided_launch_sh0.out 2>&1 &
  sleep 30
}
say "=========================================================="
say "WATCHDOG2 START — collided-cell fix; done = all 52 resolve on S3"
say "$(status | tr '\n' ' ')"
say "=========================================================="
while true; do
  sleep $CHECK
  st=$(status); res=$(echo "$st" | grep RESOLVED)
  if echo "$st" | grep -q 'MISSING none'; then
    say "ALL 52 RESOLVE — running central CWA scoring"
    bash gather_score_reeval.sh 2>&1 | tee -a logs/wd_reeval2_score.log
    say "SCORED -> results/reeval16k_pronto_scores.json"; break
  fi
  cm=$(coll_missing | grep -c .)
  if [ "$cm" -gt 0 ] && ! driver_alive; then
    say "this-box collided driver DEAD, $cm missing: $(coll_missing | tr '\n' ' ')"; relaunch; continue
  fi
  say "ok: $res | this-box collided missing $cm | driver $(driver_alive && echo alive || echo done) | gpu $(gpu_busy && echo busy || echo idle) | relaunches=$relaunches"
done
say "WATCHDOG2 DONE"
