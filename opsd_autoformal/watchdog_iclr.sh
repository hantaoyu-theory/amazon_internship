#!/bin/bash
# =============================================================================================
# WATCHDOG for run_iclr_table.sh — monitors one privilege's 9-cell table and self-heals.
#
#   ./watchdog_iclr.sh gold     # inst1
#   ./watchdog_iclr.sh vocab    # inst2
#   ./watchdog_iclr.sh base     # inst3
#
# Launch it AFTER (or before) the runner; it is idempotent and will relaunch the runner if absent.
#
# ---------------------------------------------------------------------------------------------
# WHY THE PROGRESS SIGNAL IS THE SUB-LOGS AND NOT THE MAIN LOG  (the load-bearing design choice)
#
# run_iclr_table.sh's main log goes SILENT for long stretches by design:
#   - a training cell writes nothing to it for ~14 min (static) or ~3.5 h (opd)
#   - stage 4 writes nothing to it for ~35 min while ProofWriter-300 + FOLIO-203 x 8 run in parallel
#     (CF-763 was dropped from this run, so stage 4 is no longer the ~90 min silent stretch)
# A naive "main log unchanged for 20 min => hung" rule would therefore KILL A HEALTHY RUN,
# repeatedly, and would do it worst during the most expensive stage. So health is measured as the
# newest mtime across the main log AND every per-stage sub-log (train logs, eval logs, gen shard
# logs). vLLM's tqdm and the HF trainer both write every few seconds, so a genuinely healthy run
# always has activity < 60 s old. That makes a 25-minute silence a real signal instead of a guess.
# ---------------------------------------------------------------------------------------------
# WHAT IT FIXES ITSELF (deterministic — no judgement needed, no agent spawned):
#   DEAD          orchestrator process gone, table incomplete        -> relaunch (resumable)
#   HANG          no sub-log activity for 25 min AND all GPUs idle   -> kill tree, relaunch
#   NCCL_TIMEOUT  NCCL watchdog/heartbeat abort in a train log       -> kill tree, relaunch
#                 (this exact failure killed the KK run 5.5 h in, so it is handled by hand)
#
# WHAT IT ESCALATES TO A CLAUDE AGENT (needs judgement — a blind restart would just repeat it):
#   OOM               CUDA out of memory                 (a config decision, not a retry)
#   WEDGED            GPUs busy but zero output for 60 min
#   CELL_FAIL         the runner wrote to its .failures file
#   NO_CKPT           a cell finished training with 0 checkpoints
#   INGEST_MISMATCH   S3 adapter count != local checkpoint count
#   REPEAT_RELAUNCH   3 relaunches with no cell completing in between (self-heal is not working)
#
# SAFETY RULES BAKED IN:
#   * flock singleton: two watchdogs fighting over one run is worse than none.
#   * Kills by exact PID only. Never a bare or compound pkill.
#   * Process matching uses  python3?[^|]*(opsd_train|eval|gen)\.py  -- NOT  pgrep -f 'eval.py|...'
#     which also matches the watchdog's OWN diagnostic grep and deadlocks the gate. That bug has
#     bitten this project before; do not "simplify" the pattern.
#   * Relaunch cooldown, and a hard cap on both relaunches and spawned agents.
#   * The escalated agent is told explicitly what it may NOT touch (registry data, protocol
#     constants, other privileges' folders).
# =============================================================================================
set -u
cd "$(dirname "$0")"

PRIV="${1:?usage: ./watchdog_iclr.sh <gold|vocab|base>}"
case "$PRIV" in gold|vocab|base) ;; *) echo "bad privilege '$PRIV'"; exit 1;; esac

# singleton -- a second watchdog on the same privilege exits immediately
exec 9>"/tmp/wd_iclr_${PRIV}.lock"
flock -n 9 || { echo "another watchdog for '$PRIV' is already running; exiting"; exit 0; }

export PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
REGION=eu-south-1
REG=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_proverqa_newprompt/checkpoint
RUNNER=run_iclr_table.sh
LOG=logs/iclr_${PRIV}.log
FAILLOG=logs/iclr_${PRIV}.failures
WDLOG=logs/wd_iclr_${PRIV}.log
NCELLS=9

CHECK=120               # poll every 2 min
STALL_SEC=1500          # 25 min with no sub-log activity AND idle GPUs => hung
WEDGE_SEC=3600          # 60 min with no sub-log activity but BUSY GPUs => wedged, needs judgement
COOLDOWN=900            # min 15 min between relaunches, so we never thrash
MAX_RELAUNCH=6
MAX_AGENTS=8
AGENT_MODEL=claude-opus-5

relaunches=0; agents=0; last_relaunch=0
declare -A SEEN_INCIDENT=()

ts(){ date +%H:%M:%S; }
say(){ echo "[wd $(ts)] $*" | tee -a "$WDLOG"; }

# ---------------------------------------------------------------------------------------------
# health signals
# ---------------------------------------------------------------------------------------------

# newest mtime across the main log AND every per-stage sub-log. See the header for why.
newest_activity(){ local newest=0 m
  for f in "$LOG" logs/iclr_${PRIV}_*_train.log logs/eval_iclr_${PRIV}_*.log \
           logs/gen_teach_*_${PRIV}.shard*.log logs/gen_dps_*_${PRIV}.shard*.log; do
    [ -f "$f" ] || continue
    m=$(stat -c %Y "$f" 2>/dev/null || echo 0)
    [ "$m" -gt "$newest" ] && newest=$m
  done
  echo "$newest"
}

# authoritative coarse progress: how many of THIS privilege's 9 cells have adapters in the registry
count_done(){ local n=0
  for T in 1.7b 4b 8b; do for M in sft ladder opd; do
    aws s3 ls "$REG/qwen3_1.7b_seeing_${T}_${PRIV}_${M}/soft/seed1/checkpoints/" --recursive \
      --region $REGION 2>/dev/null | grep -q adapter_model && n=$((n+1))
  done; done
  echo "$n"
}

orch_alive(){ ps -eo cmd 2>/dev/null | grep -qE "[b]ash .*${RUNNER}|[.]/${RUNNER}"; }
gpu_busy(){ [ "$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null \
              | awk '$1>10{c++}END{print c+0}')" -gt 0 ]; }

# our compute PIDs, matched SAFELY: the pattern requires a python interpreter before the script
# name, so the watchdog's own `grep`/`ps` command lines can never match themselves.
compute_pids(){ ps -eo pid,cmd 2>/dev/null \
  | grep -E "python3?[^|]*(opsd_train|eval|gen)\.py" | grep -v grep | awk '{print $1}'; }

# newest sub-log of each kind, for error scanning
newest_sublogs(){ ls -t logs/iclr_${PRIV}_*_train.log logs/eval_iclr_${PRIV}_*.log 2>/dev/null | head -12; }

# Sub-logs that count as EVIDENCE ABOUT THE CURRENT ATTEMPT. A crashed train log keeps its crash
# signature forever, so scanning every log unconditionally would re-detect the SAME dead crash after
# the relaunch that already fixed it, and thrash relaunch->detect->relaunch. A log only counts if it
# was written after the last relaunch (mtime > last_relaunch); the runner truncates each cell's log
# with `>` on restart, so a genuinely recurring crash reappears immediately with a fresh mtime.
active_sublogs(){ local f m
  for f in $(newest_sublogs); do
    m=$(stat -c %Y "$f" 2>/dev/null || echo 0)
    [ "$m" -gt "$last_relaunch" ] && echo "$f"
  done
}

# ---------------------------------------------------------------------------------------------
# remediation
# ---------------------------------------------------------------------------------------------
kill_tree(){
  say "killing runner tree + compute apps by exact PID"
  for p in $(ps -eo pid,cmd 2>/dev/null | grep -E "[b]ash .*${RUNNER}|[.]/${RUNNER}" | awk '{print $1}'); do
    kill -9 "$p" 2>/dev/null; done
  for p in $(ps -eo pid,cmd 2>/dev/null | grep -E "[a]ccelerate (launch|_cli)" | awk '{print $1}'); do
    kill -9 "$p" 2>/dev/null; done
  for p in $(compute_pids); do kill -9 "$p" 2>/dev/null; done
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sort -u); do
    kill -9 "$p" 2>/dev/null; done
  sleep 10
}

relaunch(){ local why="$1" now; now=$(date +%s)
  if [ $((now - last_relaunch)) -lt $COOLDOWN ] && [ "$last_relaunch" -ne 0 ]; then
    say "relaunch suppressed (cooldown, $(( (COOLDOWN - (now-last_relaunch)) / 60 ))m left) — reason was: $why"
    return 0
  fi
  if [ "$relaunches" -ge "$MAX_RELAUNCH" ]; then
    escalate REPEAT_RELAUNCH "hit MAX_RELAUNCH=$MAX_RELAUNCH; last reason '$why'. Self-healing is not working."
    return 0
  fi
  relaunches=$((relaunches+1)); last_relaunch=$now
  say "RELAUNCH #$relaunches ($why) — runner is resumable and skips cells already in the registry"
  kill_tree
  # clear partial generation shards, which a resume would otherwise concatenate
  rm -f results/iclr/*.shard[0-7].jsonl 2>/dev/null
  nohup ./"$RUNNER" "$PRIV" >> "$LOG" 2>&1 &
  sleep 30
}

# ---------------------------------------------------------------------------------------------
# escalation: spawn a Claude agent to diagnose AND fix what a blind restart cannot
# ---------------------------------------------------------------------------------------------
escalate(){ local kind="$1" detail="$2"
  local key="$kind"
  if [ "${SEEN_INCIDENT[$key]:-0}" = "1" ]; then
    say "escalation '$kind' already dispatched once; not repeating"; return 0
  fi
  if [ "$agents" -ge "$MAX_AGENTS" ]; then
    say "AGENT CAP $MAX_AGENTS reached — NOT spawning for '$kind'. HUMAN ATTENTION NEEDED: $detail"
    return 0
  fi
  SEEN_INCIDENT[$key]=1; agents=$((agents+1))
  local out="logs/wd_agent_${PRIV}_${kind}_${agents}.log"
  say "ESCALATING '$kind' to agent #$agents -> $out"
  say "   detail: $detail"

  local ctx
  ctx=$(printf '%s\n' \
    "INCIDENT: $kind" \
    "DETAIL: $detail" \
    "PRIVILEGE: $PRIV   CELLS INGESTED: $(count_done)/$NCELLS   RELAUNCHES SO FAR: $relaunches")

  local prompt
  prompt=$(cat <<PROMPT
You are the on-call agent for a running ICLR experiment in /home/ubuntu/hantaoyu/opsd_autoformal.
A watchdog (watchdog_iclr.sh) detected a problem it cannot fix deterministically and dispatched you.

$ctx

THE RUN: ./run_iclr_table.sh $PRIV trains 9 cells (teachers Qwen3-1.7B/4B/8B x methods sft/ladder/opd)
distilling into a base Qwen3-1.7B student on ProverQA, then evaluates every checkpoint. Read
run_iclr_table.sh first -- it is the authority on what should be happening. Logs: $LOG (main),
logs/iclr_${PRIV}_*_train.log, logs/eval_iclr_${PRIV}_*.log, $FAILLOG. The watchdog's own log is $WDLOG.

YOUR JOB: diagnose the root cause from the logs, then FIX IT so the run completes correctly.

YOU MAY:
 - read any log, script or result file; run diagnostics (nvidia-smi, ps, aws s3 ls, python)
 - kill wedged processes BY EXACT PID (never a bare or compound pkill)
 - relaunch ./run_iclr_table.sh $PRIV -- it is resumable and skips cells already in the registry
 - delete partial/corrupt LOCAL artifacts under results/iclr/ or /opt/dlami/nvme/ckpt_iclr/
 - edit run_iclr_table.sh ONLY to fix a genuine bug, or to reduce memory pressure on OOM
   (e.g. --gpu-mem, gradient checkpointing, fewer concurrent evals). Say exactly what you changed.

YOU MUST NOT:
 - delete or overwrite anything under the S3 registry other than this privilege's own 9 cells
 - touch another privilege's folders (inst2 owns vocab, inst3 owns base)
 - change any protocol constant: 8192 max length, 400 steps / save-50, 8 eval samples, temp 0.7,
   forward KL with beta 0, clipping off, all 1200 training rows (--no-gold-filter). These are fixed
   by the paper's design. If the ONLY way to fix the problem is to change one of them, DO NOT --
   stop and write the recommendation to $WDLOG instead.
 - edit run_iclr_table.sh while it is executing: bash reads a running script lazily and an edit can
   corrupt execution. Kill it first, then edit, then relaunch.

When done, append a one-paragraph summary to $WDLOG prefixed "[agent $kind]" stating: root cause,
what you changed, whether the run is healthy again, and anything a human must still decide.
PROMPT
)

  nohup claude -p "$prompt" \
    --model "$AGENT_MODEL" \
    --permission-mode acceptEdits \
    --allowedTools "Bash,Read,Edit,Write,Grep,Glob" \
    > "$out" 2>&1 &
}

# ---------------------------------------------------------------------------------------------
# error scanners
# ---------------------------------------------------------------------------------------------
# Distributed-death signatures, taken from the ACTUAL log of the crash that killed the KK run 5.5 h
# in -- not from memory. That log contains, verbatim:
#     [PG ID 0 ... ] Heartbeat monitor timed out! ...        (c10d::ProcessGroupNCCL::HeartbeatMonitor)
#     Exception raised from recvBytes at /pytorch/torch/csrc/distributed/c10d/Utils.hpp:682
# The first version of this scanner searched lowercase "heartbeat" with no -i and therefore scored
# ZERO on that very log -- it would have missed the one failure it was written for. Validated now:
#     KK crash log                      -> 16 matches
#     the live healthy cell-1 train log ->  0 matches
#     all 86 logs that reached train_runtime (i.e. finished) -> 0 flagged
# The benign "destroy_process_group() was not called" warning is deliberately NOT in the pattern:
# it appears in healthy logs.
NCCL_RE='HeartbeatMonitor|Heartbeat monitor timed out|Watchdog caught collective|NCCL.*(timed out|timeout)|ProcessGroupNCCL.*(abort|Timeout)|Exception raised from recvBytes|ChildFailedError|torch\.distributed\.elastic\.multiprocessing\.api:failed|Signal [6-9] \(SIG'

scan_nccl(){ local f
  for f in $(active_sublogs); do
    grep -qiE "$NCCL_RE" "$f" 2>/dev/null && { echo "$f"; return 0; }
  done; return 1
}
scan_oom(){ local f
  for f in $(active_sublogs); do
    grep -qiE "CUDA out of memory|torch\.OutOfMemoryError|CUDA error: out of memory|c10::OutOfMemoryError" \
      "$f" 2>/dev/null && { echo "$f"; return 0; }
  done; return 1
}

# ---------------------------------------------------------------------------------------------
# SELF-TEST: WD_SELFTEST=1 ./watchdog_iclr.sh <priv>
# Prints every health signal and exits WITHOUT killing or relaunching anything. Run this against a
# known-HEALTHY run before trusting the watchdog: if it reports stall/dead while the run is fine,
# the watchdog would have killed a good run.
# ---------------------------------------------------------------------------------------------
if [ "${WD_SELFTEST:-0}" = "1" ]; then
  now=$(date +%s); act=$(newest_activity); age=$(( now - act ))
  echo "=== watchdog self-test: privilege=$PRIV ==="
  echo "  cells ingested        : $(count_done)/$NCELLS"
  echo "  orchestrator alive    : $(orch_alive && echo YES || echo NO)"
  echo "  gpu busy (any >10%)   : $(gpu_busy && echo YES || echo NO)"
  echo "  main log age          : $(( now - $(stat -c %Y "$LOG" 2>/dev/null || echo "$now") ))s  <- silent by design during train/stage-4"
  echo "  NEWEST SUB-LOG age    : ${age}s   <- THE health signal; must be small on a healthy run"
  echo "  sub-logs watched      : $(ls logs/iclr_${PRIV}_*_train.log logs/eval_iclr_${PRIV}_*.log 2>/dev/null | wc -l)"
  echo "  compute PIDs matched  : $(compute_pids | tr '\n' ' ')"
  echo "  self-match check      : $(compute_pids | wc -l) pids; watchdog's own pid $$ present? $(compute_pids | grep -qx $$ && echo 'YES <-- BUG' || echo 'no (correct)')"
  echo "  NCCL signature        : $(scan_nccl >/dev/null && echo "FOUND in $(scan_nccl)" || echo none)"
  echo "  OOM signature         : $(scan_oom  >/dev/null && echo "FOUND in $(scan_oom)"  || echo none)"
  # DETECTOR PROOF: a scanner that never fires is indistinguishable from a healthy run. Replay the
  # verbatim signature lines from the crash that killed the KK run and require a hit. If this says
  # BROKEN, the watchdog is blind to distributed death and must not be trusted.
  probe=$(mktemp); { echo "[PG ID 0 PG GUID 0(default_pg) Rank 3] Heartbeat monitor timed out!"
    echo "Exception raised from recvBytes at /pytorch/torch/csrc/distributed/c10d/Utils.hpp:682"
    echo "frame #5: c10d::ProcessGroupNCCL::HeartbeatMonitor::runLoop() + 0x398"; } > "$probe"
  echo "  detector proof (NCCL) : $(grep -ciE "$NCCL_RE" "$probe") hits on replayed crash lines \
$([ "$(grep -ciE "$NCCL_RE" "$probe")" -gt 0 ] && echo 'OK' || echo 'BROKEN <-- DO NOT TRUST')"
  printf 'torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB\n' > "$probe"
  echo "  detector proof (OOM)  : $(grep -ciE "CUDA out of memory|torch\.OutOfMemoryError" "$probe") hits \
$([ "$(grep -ciE 'CUDA out of memory' "$probe")" -gt 0 ] && echo 'OK' || echo 'BROKEN <-- DO NOT TRUST')"
  rm -f "$probe"
  if [ -f logs/kk_opd_gold_t1.7b_train.log ]; then
    echo "  real crash log (KK)   : $(grep -ciE "$NCCL_RE" logs/kk_opd_gold_t1.7b_train.log) hits (must be >0)"
  fi
  echo "  failures file         : $([ -s "$FAILLOG" ] && tr '\n' ';' < "$FAILLOG" || echo empty)"
  echo "  --- verdict ---"
  if [ "$age" -lt 300 ]; then echo "  HEALTHY: activity ${age}s ago, no action would be taken."
  elif [ "$age" -ge "$STALL_SEC" ] && ! gpu_busy; then echo "  WOULD RELAUNCH (stall + idle GPUs)"
  elif [ "$age" -ge "$WEDGE_SEC" ]; then echo "  WOULD ESCALATE (wedged: silent but GPUs busy)"
  else echo "  WATCHING: ${age}s since activity, below the ${STALL_SEC}s stall threshold."
  fi
  exit 0
fi

# ---------------------------------------------------------------------------------------------
# main loop
# ---------------------------------------------------------------------------------------------
mkdir -p logs
say "=========================================================="
say "WATCHDOG START  privilege=$PRIV  cells=$(count_done)/$NCELLS"
say "stall=${STALL_SEC}s(idle GPU) wedge=${WEDGE_SEC}s(busy GPU) cooldown=${COOLDOWN}s"
say "max relaunches=$MAX_RELAUNCH  max agents=$MAX_AGENTS  agent model=$AGENT_MODEL"
say "=========================================================="

last_cells=$(count_done); last_change=$(date +%s); cells_at_last_relaunch=$last_cells

while true; do
  sleep $CHECK
  now=$(date +%s)
  cells=$(count_done)

  # ---- done? ----
  if [ "$cells" -ge "$NCELLS" ] || grep -q "ICLR TABLE $PRIV COMPLETE" "$LOG" 2>/dev/null; then
    say "TABLE COMPLETE ($cells/$NCELLS cells in registry)"
    [ -s "$FAILLOG" ] && { say "but .failures is NON-EMPTY:"; cat "$FAILLOG" | tee -a "$WDLOG"; \
      escalate CELL_FAIL "table reported complete but $FAILLOG is non-empty: $(tr '\n' ';' < "$FAILLOG")"; }
    break
  fi

  act=$(newest_activity); age=$(( now - act )); stalled=$(( now - last_change ))

  # ---- progress? (a cell ingested, or any sub-log wrote in the last 5 min) ----
  if [ "$cells" -gt "$last_cells" ] || [ "$age" -lt 300 ]; then
    [ "$cells" -gt "$last_cells" ] && say "progress: $cells/$NCELLS cells ingested"
    last_cells=$cells; last_change=$now
  fi

  # ---- hard error signatures first: they are actionable regardless of timers ----
  if f=$(scan_nccl); then
    say "NCCL abort/heartbeat timeout detected in $f (the failure that killed the KK run)"
    relaunch "NCCL_TIMEOUT in $(basename "$f")"
    continue
  fi
  if f=$(scan_oom); then
    escalate OOM "CUDA OOM in $f — a blind relaunch would just repeat it; needs a memory-config decision."
    continue
  fi
  if [ -s "$FAILLOG" ]; then
    escalate CELL_FAIL "runner wrote failures: $(tr '\n' ';' < "$FAILLOG")"
  fi
  if grep -qE "\] 0 checkpoints" "$LOG" 2>/dev/null; then
    escalate NO_CKPT "a cell finished training with 0 checkpoints — see $LOG and the matching *_train.log"
  fi
  if grep -qE "S3 adapter count .* !=" "$FAILLOG" 2>/dev/null; then
    escalate INGEST_MISMATCH "S3 adapter count does not match the local checkpoint count"
  fi

  # ---- liveness ----
  if ! orch_alive; then
    say "orchestrator NOT running ($cells/$NCELLS done)"
    relaunch "orchestrator DEAD"
    continue
  fi
  if [ "$stalled" -ge "$WEDGE_SEC" ] && gpu_busy; then
    escalate WEDGED "no sub-log output for $((stalled/60)) min but GPUs are still busy — likely a wedged \
collective or an infinite generation loop. Do not just restart; find out which stage and why."
    last_change=$now
    continue
  fi
  if [ "$stalled" -ge "$STALL_SEC" ] && ! gpu_busy; then
    say "STALL: no sub-log activity for $((stalled/60)) min and every GPU idle"
    relaunch "HANG (${stalled}s silent, GPUs idle)"
    continue
  fi

  # ---- self-heal not working? ----
  if [ "$relaunches" -ge 3 ] && [ "$cells" -le "$cells_at_last_relaunch" ]; then
    escalate REPEAT_RELAUNCH "$relaunches relaunches and still $cells/$NCELLS cells — the deterministic \
fixes are not working. Find the real root cause."
  fi
  [ "$relaunches" -gt 0 ] && cells_at_last_relaunch=$cells

  say "ok: $cells/$NCELLS cells | activity ${age}s ago | gpu $(gpu_busy && echo busy || echo idle) | relaunches=$relaunches agents=$agents"
done

say "WATCHDOG DONE for $PRIV ($(count_done)/$NCELLS cells, $relaunches relaunches, $agents agents spawned)"
