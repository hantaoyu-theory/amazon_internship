#!/bin/bash
# =============================================================================================
# WATCHDOG for run_iclr_table_pw.sh — monitors ONE teacher's 6-cell ProofWriter table and self-heals.
#
#   ./watchdog_iclr_pw.sh 1.7b     # inst2
#   ./watchdog_iclr_pw.sh 4b       # inst3
#
# Same design as watchdog_iclr.sh (read its header for the full rationale). The ONE structural
# difference: the ProofWriter run is parametrized by TEACHER (each box does gold+base), not by
# privilege, so this watchdog counts 6 cells (2 privileges x 3 methods) and relaunches
# ./run_iclr_table_pw.sh <teacher>.
#
# WHY THE PROGRESS SIGNAL IS THE SUB-LOGS AND NOT THE MAIN LOG:
# the main log goes silent for ~14 min (static cell) / ~3.5 h (opd cell) / ~15 min (stage-4 transfer)
# by design. Health is the newest mtime across the main log AND every per-stage sub-log; vLLM tqdm and
# the HF trainer write every few seconds, so a healthy run always has activity < 60 s old.
#
# FIXES ITSELF (deterministic): DEAD orchestrator, HANG (25 min no sub-log + idle GPUs), NCCL abort.
# ESCALATES TO A CLAUDE AGENT (needs judgement): OOM, WEDGED (60 min silent, GPUs busy), CELL_FAIL,
# NO_CKPT, INGEST_MISMATCH, REPEAT_RELAUNCH.
#
# SAFETY: flock singleton; kills by EXACT PID only; compute matched by
# python3?[^|]*(opsd_train|eval|gen)\.py (never `pgrep -f 'eval.py|...'`, which self-matches and
# deadlocks — that bug has bitten this project before); relaunch cooldown + hard caps.
# =============================================================================================
set -u
cd "$(dirname "$0")"

TEACHER="${1:?usage: ./watchdog_iclr_pw.sh <1.7b|4b>}"
case "$TEACHER" in 1.7b|4b) ;; *) echo "bad teacher '$TEACHER' (use 1.7b|4b)"; exit 1;; esac
T="$TEACHER"

# singleton -- a second watchdog on the same teacher exits immediately
exec 9>"/tmp/wd_iclr_pw_${T}.lock"
flock -n 9 || { echo "another watchdog for teacher '$T' is already running; exiting"; exit 0; }

export PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
REGION=eu-south-1
REG=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_proofwriter_indomain/checkpoint
RUNNER=run_iclr_table_pw.sh
LOG=logs/iclr_pw_${T}.log
FAILLOG=logs/iclr_pw_${T}.failures
WDLOG=logs/wd_iclr_pw_${T}.log
NCELLS=6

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
  for f in "$LOG" logs/iclr_pw_*_train.log logs/eval_iclr_pw_*.log \
           logs/gen_teach_${T}_*.shard*.log logs/gen_dps_${T}_*.shard*.log; do
    [ -f "$f" ] || continue
    m=$(stat -c %Y "$f" 2>/dev/null || echo 0)
    [ "$m" -gt "$newest" ] && newest=$m
  done
  echo "$newest"
}

# authoritative coarse progress: how many of THIS teacher's 6 cells have adapters in the registry
count_done(){ local n=0
  for P in gold base; do for M in sft ladder opd; do
    aws s3 ls "$REG/qwen3_1.7b_seeing_${T}_${P}_${M}/soft/seed1/checkpoints/" --recursive \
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
newest_sublogs(){ ls -t logs/iclr_pw_*_train.log logs/eval_iclr_pw_*.log 2>/dev/null | head -12; }

# Sub-logs that count as EVIDENCE ABOUT THE CURRENT ATTEMPT (mtime > last_relaunch); the runner
# truncates each cell's log with `>` on restart, so a genuinely recurring crash reappears with a
# fresh mtime instead of thrashing relaunch->detect->relaunch on a stale crash signature.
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
  rm -f results/iclr_pw/*.shard[0-7].jsonl 2>/dev/null
  nohup ./"$RUNNER" "$T" >> "$LOG" 2>&1 &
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
  local out="logs/wd_agent_pw_${T}_${kind}_${agents}.log"
  say "ESCALATING '$kind' to agent #$agents -> $out"
  say "   detail: $detail"

  local ctx
  ctx=$(printf '%s\n' \
    "INCIDENT: $kind" \
    "DETAIL: $detail" \
    "TEACHER: $T   CELLS INGESTED: $(count_done)/$NCELLS   RELAUNCHES SO FAR: $relaunches")

  local prompt
  prompt=$(cat <<PROMPT
You are the on-call agent for a running ICLR experiment in /home/ubuntu/hantaoyu/opsd_autoformal.
A watchdog (watchdog_iclr_pw.sh) detected a problem it cannot fix deterministically and dispatched you.

$ctx

THE RUN: ./run_iclr_table_pw.sh $T trains 6 cells (privileges gold/base x methods sft/ladder/opd)
distilling a Qwen3-$T teacher into a base Qwen3-1.7B student ON PROOFWRITER (in-domain), then
evaluates every checkpoint on ProofWriter-300 and the OOD transfer flip (ProverQA-300 + FOLIO-203) on
the peak checkpoint. Read run_iclr_table_pw.sh first -- it is the authority on what should be
happening. Logs: $LOG (main), logs/iclr_pw_*_train.log, logs/eval_iclr_pw_*.log, $FAILLOG. The
watchdog's own log is $WDLOG.

YOUR JOB: diagnose the root cause from the logs, then FIX IT so the run completes correctly.

YOU MAY:
 - read any log, script or result file; run diagnostics (nvidia-smi, ps, aws s3 ls, python)
 - kill wedged processes BY EXACT PID (never a bare or compound pkill)
 - relaunch ./run_iclr_table_pw.sh $T -- it is resumable and skips cells already in the registry
 - delete partial/corrupt LOCAL artifacts under results/iclr_pw/ or /opt/dlami/nvme/ckpt_iclr_pw/
 - edit run_iclr_table_pw.sh ONLY to fix a genuine bug, or to reduce memory pressure on OOM
   (e.g. --gpu-mem, gradient checkpointing, fewer concurrent evals). Say exactly what you changed.

YOU MUST NOT:
 - delete or overwrite anything under the S3 registry other than THIS teacher's own 6 cells
   (registry/qwen3_proofwriter_indomain/checkpoint/qwen3_1.7b_seeing_${T}_*)
 - touch the other teacher's folders (inst2 owns the 1.7b teacher, inst3 owns the 4b teacher) or the
   ProverQA registry (qwen3_proverqa_newprompt)
 - change any protocol constant: 8192 max length, 400 steps / save-50, 8 eval samples, temp 0.7,
   forward KL with beta 0, clipping off, all 1200 training rows (--no-gold-filter). These are fixed
   by the paper's design. If the ONLY way to fix the problem is to change one of them, DO NOT --
   stop and write the recommendation to $WDLOG instead.
 - edit run_iclr_table_pw.sh while it is executing: bash reads a running script lazily and an edit can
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
# error scanners (signatures taken verbatim from the crash that killed the KK run 5.5 h in)
# ---------------------------------------------------------------------------------------------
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
# SELF-TEST: WD_SELFTEST=1 ./watchdog_iclr_pw.sh <teacher>
# Prints every health signal and exits WITHOUT killing or relaunching anything. Run this against a
# known-HEALTHY run before trusting the watchdog.
# ---------------------------------------------------------------------------------------------
if [ "${WD_SELFTEST:-0}" = "1" ]; then
  now=$(date +%s); act=$(newest_activity); age=$(( now - act ))
  echo "=== watchdog self-test: teacher=$T ==="
  echo "  cells ingested        : $(count_done)/$NCELLS"
  echo "  orchestrator alive    : $(orch_alive && echo YES || echo NO)"
  echo "  gpu busy (any >10%)   : $(gpu_busy && echo YES || echo NO)"
  echo "  main log age          : $(( now - $(stat -c %Y "$LOG" 2>/dev/null || echo "$now") ))s  <- silent by design during train/stage-4"
  echo "  NEWEST SUB-LOG age    : ${age}s   <- THE health signal; must be small on a healthy run"
  echo "  sub-logs watched      : $(ls logs/iclr_pw_*_train.log logs/eval_iclr_pw_*.log 2>/dev/null | wc -l)"
  echo "  compute PIDs matched  : $(compute_pids | tr '\n' ' ')"
  echo "  self-match check      : $(compute_pids | wc -l) pids; watchdog's own pid $$ present? $(compute_pids | grep -qx $$ && echo 'YES <-- BUG' || echo 'no (correct)')"
  echo "  NCCL signature        : $(scan_nccl >/dev/null && echo "FOUND in $(scan_nccl)" || echo none)"
  echo "  OOM signature         : $(scan_oom  >/dev/null && echo "FOUND in $(scan_oom)"  || echo none)"
  # DETECTOR PROOF: replay the verbatim signature lines from the KK crash and require a hit.
  probe=$(mktemp); { echo "[PG ID 0 PG GUID 0(default_pg) Rank 3] Heartbeat monitor timed out!"
    echo "Exception raised from recvBytes at /pytorch/torch/csrc/distributed/c10d/Utils.hpp:682"
    echo "frame #5: c10d::ProcessGroupNCCL::HeartbeatMonitor::runLoop() + 0x398"; } > "$probe"
  echo "  detector proof (NCCL) : $(grep -ciE "$NCCL_RE" "$probe") hits on replayed crash lines \
$([ "$(grep -ciE "$NCCL_RE" "$probe")" -gt 0 ] && echo 'OK' || echo 'BROKEN <-- DO NOT TRUST')"
  printf 'torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB\n' > "$probe"
  echo "  detector proof (OOM)  : $(grep -ciE "CUDA out of memory|torch\.OutOfMemoryError" "$probe") hits \
$([ "$(grep -ciE 'CUDA out of memory' "$probe")" -gt 0 ] && echo 'OK' || echo 'BROKEN <-- DO NOT TRUST')"
  rm -f "$probe"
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
say "WATCHDOG START  teacher=$T  cells=$(count_done)/$NCELLS"
say "stall=${STALL_SEC}s(idle GPU) wedge=${WEDGE_SEC}s(busy GPU) cooldown=${COOLDOWN}s"
say "max relaunches=$MAX_RELAUNCH  max agents=$MAX_AGENTS  agent model=$AGENT_MODEL"
say "=========================================================="

last_cells=$(count_done); last_change=$(date +%s); cells_at_last_relaunch=$last_cells

while true; do
  sleep $CHECK
  now=$(date +%s)
  cells=$(count_done)

  # ---- done? ----
  if [ "$cells" -ge "$NCELLS" ] || grep -q "PW TABLE $T COMPLETE" "$LOG" 2>/dev/null; then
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

say "WATCHDOG DONE for teacher=$T ($(count_done)/$NCELLS cells, $relaunches relaunches, $agents agents spawned)"
