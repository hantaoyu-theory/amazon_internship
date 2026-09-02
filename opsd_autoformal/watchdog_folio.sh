#!/bin/bash
# =============================================================================================
# WATCHDOG for THIS box's FOLIO in-domain chain (adapted from watchdog_iclr.sh). Monitors the 4
# cells this box owns and self-heals. No argument — the target set is fixed:
#     qwen3_1.7b_seeing_1.7b_gold_opd   qwen3_1.7b_seeing_4b_gold_opd     (opd-gold, "inst1" job)
#     qwen3_1.7b_seeing_1.7b_vocab_sft  qwen3_1.7b_seeing_4b_vocab_sft    (sft-vocab, "inst3" job)
# Launch it any time; idempotent. It relaunches the WHOLE chain if the orchestrator dies/hangs —
# run_iclr_table_folio.sh is resumable (skips any cell already ingested), so a relaunch only redoes
# the missing cells.
#
# HEALTH SIGNAL = newest mtime across the main logs AND every per-stage sub-log (train/eval/gen).
# The main log is silent for long stretches by design (opd training, the CPU Vampire rescore), so a
# naive "main log quiet => hung" rule would kill a healthy run. vLLM tqdm + the HF trainer write every
# few seconds, so genuine health always shows activity < 60s old; a 25-min silence is a real signal.
#
# SELF-HEALS (deterministic):  DEAD (orchestrator gone) -> relaunch;  HANG (25 min silent + idle GPUs)
#   -> kill tree + relaunch;  NCCL_TIMEOUT (distributed-death signature in a train log) -> kill + relaunch.
# ESCALATES to a Claude agent (needs judgement):  OOM,  WEDGED (60 min silent but GPUs busy),
#   CELL_FAIL (.failures written),  NO_CKPT (0 checkpoints),  REPEAT_RELAUNCH (self-heal not working).
#
# SAFETY: flock singleton; kills by EXACT PID only (never bare pkill); process match uses
#   python3?[^|]*(opsd_train|eval|gen)\.py  so the watchdog's own grep can't match itself; relaunch
#   cooldown + hard caps.  Self-test first:  WD_SELFTEST=1 ./watchdog_folio.sh
# =============================================================================================
set -u
cd "$(dirname "$0")"

exec 9>/tmp/wd_folio.lock
flock -n 9 || { echo "another FOLIO watchdog is already running; exiting"; exit 0; }

export PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
REGION=eu-south-1
REG=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_folio_indomain/checkpoint
CELLS="${FOLIO_WD_CELLS:-1.7b_gold_opd 4b_gold_opd 1.7b_vocab_sft 4b_vocab_sft}"   # suffix of qwen3_1.7b_seeing_<...>
NCELLS=$(echo $CELLS | wc -w)
RLOG=logs/folio_watchdog_relaunch.log     # where a watchdog-initiated relaunch logs
RELAUNCH_CMD="${FOLIO_WD_RELAUNCH:-for T in 1.7b 4b; do FOLIO_PRIVS=gold FOLIO_METHODS=opd bash run_iclr_table_folio.sh \$T; done; for T in 1.7b 4b; do FOLIO_PRIVS=vocab FOLIO_METHODS=sft bash run_iclr_table_folio.sh \$T; done}"
WDLOG=logs/wd_folio.log

CHECK=120            # poll every 2 min
STALL_SEC=1500       # 25 min no sub-log activity AND idle GPUs => hung
WEDGE_SEC=3600       # 60 min no activity but BUSY GPUs => wedged (needs judgement)
COOLDOWN=900         # >=15 min between relaunches, never thrash
MAX_RELAUNCH=6
MAX_AGENTS=4
AGENT_MODEL=claude-opus-5

relaunches=0; agents=0; last_relaunch=0
declare -A SEEN_INCIDENT=()
ts(){ date +%H:%M:%S; }
say(){ echo "[wd $(ts)] $*" | tee -a "$WDLOG"; }

# ---- health signals ----
newest_activity(){ local newest=0 m
  for f in logs/folio_*.log "$RLOG" \
           logs/iclr_folio_*_train.log logs/eval_iclr_folio_*.log logs/gen_teach_*.shard*.log; do
    [ -f "$f" ] || continue
    m=$(stat -c %Y "$f" 2>/dev/null || echo 0); [ "$m" -gt "$newest" ] && newest=$m
  done
  echo "$newest"
}

count_done(){ local n=0 c
  for c in $CELLS; do
    aws s3 ls "$REG/qwen3_1.7b_seeing_${c}/soft/seed1/checkpoints/" --recursive --region $REGION 2>/dev/null \
      | grep -q adapter_model && n=$((n+1))
  done
  echo "$n"
}

# orchestrator = the opd-gold wrapper, the sft-vocab queue waiter, an active runner, or a wd relaunch.
# [x]-trick on the first char so this ps|grep can never match its own command line.
orch_alive(){ ps -eo cmd 2>/dev/null | grep -qE "[r]un_iclr_table_folio\.sh|[q]ueue_sft_vocab\.sh|FOLIO_[P]RIVS="; }
gpu_busy(){ [ "$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null \
              | awk '$1>10{c++}END{print c+0}')" -gt 0 ]; }
compute_pids(){ ps -eo pid,cmd 2>/dev/null \
  | grep -E "python3?[^|]*(opsd_train|eval|gen)\.py" | grep -v grep | awk '{print $1}'; }

newest_sublogs(){ ls -t logs/iclr_folio_*_train.log logs/eval_iclr_folio_*.log 2>/dev/null | head -12; }
active_sublogs(){ local f m; for f in $(newest_sublogs); do
    m=$(stat -c %Y "$f" 2>/dev/null || echo 0); [ "$m" -gt "$last_relaunch" ] && echo "$f"; done; }

# ---- remediation ----
kill_tree(){
  say "killing FOLIO orchestrator tree + compute apps by exact PID"
  for p in $(ps -eo pid,cmd 2>/dev/null | grep -E "[r]un_iclr_table_folio\.sh|[q]ueue_sft_vocab\.sh|FOLIO_[P]RIVS=" | awk '{print $1}'); do kill -9 "$p" 2>/dev/null; done
  for p in $(ps -eo pid,cmd 2>/dev/null | grep -E "[a]ccelerate (launch|_cli)" | awk '{print $1}'); do kill -9 "$p" 2>/dev/null; done
  for p in $(compute_pids); do kill -9 "$p" 2>/dev/null; done
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sort -u); do kill -9 "$p" 2>/dev/null; done
  sleep 10
}

relaunch(){ local why="$1" now; now=$(date +%s)
  if [ $((now - last_relaunch)) -lt $COOLDOWN ] && [ "$last_relaunch" -ne 0 ]; then
    say "relaunch suppressed (cooldown $(( (COOLDOWN-(now-last_relaunch))/60 ))m left) — reason: $why"; return 0; fi
  if [ "$relaunches" -ge "$MAX_RELAUNCH" ]; then
    escalate REPEAT_RELAUNCH "hit MAX_RELAUNCH=$MAX_RELAUNCH; last reason '$why'. Self-heal not working."; return 0; fi
  relaunches=$((relaunches+1)); last_relaunch=$now
  say "RELAUNCH #$relaunches ($why) — runner skips cells already in the registry"
  kill_tree
  rm -f results/iclr_folio/*.shard*.jsonl 2>/dev/null    # partial gen shards a resume would concatenate
  nohup bash -c "$RELAUNCH_CMD" >> "$RLOG" 2>&1 &
  sleep 30
}

escalate(){ local kind="$1" detail="$2"
  if [ "${SEEN_INCIDENT[$kind]:-0}" = "1" ]; then say "escalation '$kind' already dispatched once; not repeating"; return 0; fi
  if [ "$agents" -ge "$MAX_AGENTS" ]; then say "AGENT CAP $MAX_AGENTS reached — HUMAN ATTENTION NEEDED: $detail"; return 0; fi
  SEEN_INCIDENT[$kind]=1; agents=$((agents+1))
  local out="logs/wd_agent_folio_${kind}_${agents}.log"
  say "ESCALATING '$kind' to agent #$agents -> $out"; say "   detail: $detail"
  local prompt
  prompt=$(cat <<PROMPT
You are the on-call agent for a running FOLIO in-domain experiment in /home/ubuntu/hantaoyu/opsd_autoformal.
A watchdog (watchdog_folio.sh) hit a problem it cannot fix deterministically and dispatched you.

INCIDENT: $kind
DETAIL: $detail
CELLS INGESTED: $(count_done)/$NCELLS   RELAUNCHES SO FAR: $relaunches

THE RUN: this box trains 4 cells into a base Qwen3-1.7B student, IN-DOMAIN on FOLIO (train 1001 / test
203, Vampire-scored), via run_iclr_table_folio.sh with env FOLIO_PRIVS / FOLIO_METHODS.
  Target cells (suffix of qwen3_1.7b_seeing_): $CELLS
Read run_iclr_table_folio.sh first — it is the authority. Logs: logs/folio_opd_gold.log,
logs/folio_sft_vocab_queued.log, logs/folio_watchdog_relaunch.log, logs/iclr_folio_*_train.log,
logs/eval_iclr_folio_*.log, logs/iclr_folio_*.failures. Watchdog log: $WDLOG.

YOUR JOB: diagnose the root cause from the logs, then FIX IT so the 4 cells complete correctly.

YOU MAY: read any log/script/result; run diagnostics; kill wedged processes BY EXACT PID (never bare
pkill); relaunch the chain (resumable, skips ingested cells) with
  nohup bash -c "$RELAUNCH_CMD" >> $RLOG 2>&1 &
delete partial/corrupt LOCAL artifacts under results/iclr_folio/ or /opt/dlami/nvme/ckpt_iclr_folio/;
edit run_iclr_table_folio.sh ONLY to fix a genuine bug or reduce memory pressure on OOM (say what you changed).

YOU MUST NOT: delete/overwrite anything in the S3 registry other than these 4 cells; touch the existing
gold_sft cells or any other dataset's registry; change any protocol constant (8192 max length, 400
steps/save-50, 8 eval samples, temp 0.7, forward-KL beta 0, clipping off, all rows --no-gold-filter). If
the only fix requires changing one, DO NOT — write the recommendation to $WDLOG. Do not edit the runner
while it executes: kill first, then edit, then relaunch.

When done, append a one-paragraph "[agent $kind]" summary to $WDLOG: root cause, what you changed,
whether the run is healthy, and anything a human must decide.
PROMPT
)
  nohup claude -p "$prompt" --model "$AGENT_MODEL" --permission-mode acceptEdits \
    --allowedTools "Bash,Read,Edit,Write,Grep,Glob" > "$out" 2>&1 &
}

# ---- error scanners (signatures verbatim from the crash that killed the KK run) ----
NCCL_RE='HeartbeatMonitor|Heartbeat monitor timed out|Watchdog caught collective|NCCL.*(timed out|timeout)|ProcessGroupNCCL.*(abort|Timeout)|Exception raised from recvBytes|ChildFailedError|torch\.distributed\.elastic\.multiprocessing\.api:failed|Signal [6-9] \(SIG'
scan_nccl(){ local f; for f in $(active_sublogs); do grep -qiE "$NCCL_RE" "$f" 2>/dev/null && { echo "$f"; return 0; }; done; return 1; }
scan_oom(){ local f; for f in $(active_sublogs); do grep -qiE "CUDA out of memory|torch\.OutOfMemoryError|CUDA error: out of memory|c10::OutOfMemoryError" "$f" 2>/dev/null && { echo "$f"; return 0; }; done; return 1; }

# ---- SELF-TEST: WD_SELFTEST=1 ./watchdog_folio.sh  (reports signals, kills/relaunches NOTHING) ----
if [ "${WD_SELFTEST:-0}" = "1" ]; then
  now=$(date +%s); act=$(newest_activity); age=$(( now - act ))
  echo "=== FOLIO watchdog self-test ==="
  echo "  cells ingested        : $(count_done)/$NCELLS"
  echo "  orchestrator alive    : $(orch_alive && echo YES || echo NO)"
  echo "  gpu busy (any >10%)   : $(gpu_busy && echo YES || echo NO)"
  echo "  NEWEST activity age   : ${age}s   <- THE health signal; must be small on a healthy run"
  echo "  sub-logs watched      : $(ls logs/iclr_folio_*_train.log logs/eval_iclr_folio_*.log 2>/dev/null | wc -l)"
  echo "  compute PIDs matched  : $(compute_pids | tr '\n' ' ')"
  echo "  self-match check      : watchdog's own pid $$ present? $(compute_pids | grep -qx $$ && echo 'YES <-- BUG' || echo 'no (correct)')"
  echo "  NCCL signature        : $(scan_nccl >/dev/null && echo "FOUND in $(scan_nccl)" || echo none)"
  echo "  OOM signature         : $(scan_oom  >/dev/null && echo "FOUND in $(scan_oom)"  || echo none)"
  probe=$(mktemp); { echo "[PG ID 0 Rank 3] Heartbeat monitor timed out!"; echo "Exception raised from recvBytes at /pytorch/.../Utils.hpp:682"; } > "$probe"
  echo "  detector proof (NCCL) : $(grep -ciE "$NCCL_RE" "$probe") hits $([ "$(grep -ciE "$NCCL_RE" "$probe")" -gt 0 ] && echo OK || echo 'BROKEN <-- DO NOT TRUST')"
  printf 'torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB\n' > "$probe"
  echo "  detector proof (OOM)  : $(grep -ciE 'CUDA out of memory|torch\.OutOfMemoryError' "$probe") hits $([ "$(grep -ciE 'CUDA out of memory' "$probe")" -gt 0 ] && echo OK || echo 'BROKEN')"
  rm -f "$probe"
  echo "  failures files        : $(cat logs/iclr_folio_*.failures 2>/dev/null | tr '\n' ';' || echo empty)"
  echo "  --- verdict ---"
  if [ "$age" -lt 300 ]; then echo "  HEALTHY: activity ${age}s ago, no action.";
  elif [ "$age" -ge "$STALL_SEC" ] && ! gpu_busy; then echo "  WOULD RELAUNCH (stall + idle GPUs)";
  elif [ "$age" -ge "$WEDGE_SEC" ]; then echo "  WOULD ESCALATE (wedged: silent but GPUs busy)";
  else echo "  WATCHING: ${age}s since activity, below ${STALL_SEC}s stall threshold."; fi
  exit 0
fi

# ---- main loop ----
mkdir -p logs
say "=========================================================="
say "FOLIO WATCHDOG START  cells=$(count_done)/$NCELLS  targets: $CELLS"
say "stall=${STALL_SEC}s(idle) wedge=${WEDGE_SEC}s(busy) cooldown=${COOLDOWN}s max_relaunch=$MAX_RELAUNCH max_agents=$MAX_AGENTS"
say "=========================================================="
last_cells=$(count_done); last_change=$(date +%s); cells_at_last_relaunch=$last_cells

while true; do
  sleep $CHECK
  now=$(date +%s); cells=$(count_done)

  if [ "$cells" -ge "$NCELLS" ]; then
    say "ALL $NCELLS CELLS INGESTED — done"
    for ff in logs/iclr_folio_*.failures; do [ -s "$ff" ] && { say "note: $ff non-empty:"; cat "$ff" | tee -a "$WDLOG"; }; done
    break
  fi

  act=$(newest_activity); age=$(( now - act )); stalled=$(( now - last_change ))
  if [ "$cells" -gt "$last_cells" ] || [ "$age" -lt 300 ]; then
    [ "$cells" -gt "$last_cells" ] && say "progress: $cells/$NCELLS cells ingested"
    last_cells=$cells; last_change=$now
  fi

  if f=$(scan_nccl); then say "NCCL abort/heartbeat timeout in $f"; relaunch "NCCL_TIMEOUT in $(basename "$f")"; continue; fi
  if f=$(scan_oom);  then escalate OOM "CUDA OOM in $f — a blind relaunch would repeat it; needs a memory-config decision."; continue; fi
  for ff in logs/iclr_folio_*.failures; do [ -s "$ff" ] && escalate CELL_FAIL "runner wrote failures: $(tr '\n' ';' < "$ff")"; done
  grep -qE "\] 0 checkpoints" logs/folio_*.log "$RLOG" 2>/dev/null \
    && escalate NO_CKPT "a cell finished training with 0 checkpoints — see the matching *_train.log"

  if ! orch_alive; then say "orchestrator NOT running ($cells/$NCELLS done)"; relaunch "orchestrator DEAD"; continue; fi
  if [ "$stalled" -ge "$WEDGE_SEC" ] && gpu_busy; then
    escalate WEDGED "no sub-log output for $((stalled/60)) min but GPUs busy — likely wedged collective or infinite gen loop."
    last_change=$now; continue; fi
  if [ "$stalled" -ge "$STALL_SEC" ] && ! gpu_busy; then
    say "STALL: no activity for $((stalled/60)) min and every GPU idle"; relaunch "HANG (${stalled}s silent, GPUs idle)"; continue; fi

  if [ "$relaunches" -ge 3 ] && [ "$cells" -le "$cells_at_last_relaunch" ]; then
    escalate REPEAT_RELAUNCH "$relaunches relaunches and still $cells/$NCELLS — deterministic fixes not working."; fi
  [ "$relaunches" -gt 0 ] && cells_at_last_relaunch=$cells

  say "ok: $cells/$NCELLS cells | activity ${age}s ago | gpu $(gpu_busy && echo busy || echo idle) | relaunches=$relaunches agents=$agents"
done
say "FOLIO WATCHDOG DONE ($(count_done)/$NCELLS cells, $relaunches relaunches, $agents agents)"
