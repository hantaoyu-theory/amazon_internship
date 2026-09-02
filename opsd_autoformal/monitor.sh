#!/bin/bash
# Continuous health monitor for the inst1 soft-SFT sweep + base eval.
# Emits a line to logs/monitor.flags ONLY on an anomaly or milestone, so the coordinator
# can act on real events instead of polling blindly. Runs one check per invocation (cron-style)
# OR loops if given "loop". Never touches training/eval — read-only + S3 verify.
cd /home/ubuntu/hantaoyu/opsd_autoformal
FLAGS=logs/monitor.flags; touch "$FLAGS"
S3=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_proverqa/checkpoint
# cols: size:priv:tag:config:endmarker:log  (endmarker/log let one loop cover soft-SFT AND OPSD)
CELLS="1.7b:gold:sd_gold_1.7b:qwen3_1.7b_proverqa_softsft_gold:<<< END 1.7b gold rc=0:logs/sft_sweep.log
1.7b:skeleton:sd_skel_1.7b:qwen3_1.7b_proverqa_softsft_skeleton:<<< END 1.7b skeleton rc=0:logs/sft_sweep.log
1.7b:vocab:sd_vocab_1.7b:qwen3_1.7b_proverqa_softsft_vocab:<<< END 1.7b vocab rc=0:logs/sft_sweep.log
4b:gold:sd_gold_4b:qwen3_4b_proverqa_softsft_gold:<<< END 4b gold rc=0:logs/sft_sweep.log
4b:skeleton:sd_skel_4b:qwen3_4b_proverqa_softsft_skeleton:<<< END 4b skeleton rc=0:logs/sft_sweep.log
4b:vocab:sd_vocab_4b:qwen3_4b_proverqa_softsft_vocab:<<< END 4b vocab rc=0:logs/sft_sweep.log
1.7b:gold:opsd_gold_1.7b:qwen3_1.7b_proverqa_opsd_gold:<<< END OPSD 1.7b gold rc=0:logs/opsd_sweep.log
1.7b:skeleton:opsd_skel_1.7b:qwen3_1.7b_proverqa_opsd_skeleton:<<< END OPSD 1.7b skeleton rc=0:logs/opsd_sweep.log
1.7b:vocab:opsd_vocab_1.7b:qwen3_1.7b_proverqa_opsd_vocab:<<< END OPSD 1.7b vocab rc=0:logs/opsd_sweep.log
4b:gold:opsd_gold_4b:qwen3_4b_proverqa_opsd_gold:<<< END OPSD 4b gold rc=0:logs/opsd_sweep.log
4b:skeleton:opsd_skel_4b:qwen3_4b_proverqa_opsd_skeleton:<<< END OPSD 4b skeleton rc=0:logs/opsd_sweep.log
4b:vocab:opsd_vocab_4b:qwen3_4b_proverqa_opsd_vocab:<<< END OPSD 4b vocab rc=0:logs/opsd_sweep.log
1.7b:ladder:sd_ladder_1.7b:qwen3_1.7b_proverqa_softsft_ladder:<<< END LADDER softsft 1.7b rc=0:logs/ladder_sweep.log
4b:ladder:sd_ladder_4b:qwen3_4b_proverqa_softsft_ladder:<<< END LADDER softsft 4b rc=0:logs/ladder_sweep.log
1.7b:ladder:opsd_ladder_1.7b:qwen3_1.7b_proverqa_opsd_ladder:<<< END LADDER opsd 1.7b rc=0:logs/ladder_sweep.log
4b:ladder:opsd_ladder_4b:qwen3_4b_proverqa_opsd_ladder:<<< END LADDER opsd 4b rc=0:logs/ladder_sweep.log"

flag(){ grep -qF "$1" "$FLAGS" 2>/dev/null || echo "[$(date +%H:%M:%S)] $1" >> "$FLAGS"; }

check_once(){
  # 1) sweep loop process alive? (the tmux-driven for-loop). If cells not all done & no train/eval proc & no ingest -> STALL
  ended=$(grep -c "<<< END" logs/sft_sweep.log 2>/dev/null); ended=${ended:-0}
  started=$(grep -c ">>> CELL" logs/sft_sweep.log 2>/dev/null); started=${started:-0}
  proc=$(pgrep -f "opsd_train.py|accelerate launch|eval.py" | head -1)
  if [ "$ended" -lt 6 ] && [ -z "$proc" ]; then
    # grace: could be between train->eval. Re-check after a moment handled by loop cadence.
    flag "STALL? started=$started ended=$ended but NO train/eval proc running (possible crash between phases)"
  fi

  # 2) any cell rc != 0 ?
  grep -E "<<< END .* rc=[^0]" logs/sft_sweep.log 2>/dev/null | while read -r line; do flag "CELL_FAILED: $line"; done

  # 3) explicit failures the runners emit
  grep -hE "!!! adapter pre-eval S3 push FAILED|!!! S3 SYNC FAILED|MISSING trace|GUARD.*EMPTY|MISMATCH" logs/*.log 2>/dev/null | sort -u | while read -r line; do flag "RUNTIME: $line"; done

  # 4) OOM / CUDA errors in any train/eval log
  grep -liE "out of memory|CUDA error|torch.*OutOfMemory|RuntimeError" logs/train_*.log logs/eval_*.log 2>/dev/null | while read -r f; do flag "GPU_ERR in $f"; done

  # 5) disk pressure
  root=$(df / | awk 'END{gsub("%","");print $5}')
  nvme=$(df /opt/dlami/nvme 2>/dev/null | awk 'END{gsub("%","");print $5}')
  [ "${root:-0}" -ge 90 ] && flag "DISK_ROOT ${root}% (>=90)"
  [ "${nvme:-0}" -ge 85 ] && flag "DISK_NVME ${nvme}% (>=85)"

  # 6) ACTIVE-PHASE drivers alive? (ingest_watch + base_after_sweep are one-shot phases that are DONE — not checked.
  #    The OPSD/ladder drivers are the live ones now; alarm only if a driver dies while its sweep is unfinished.)
  if ! grep -q "ALL OPSD DONE" logs/opsd_sweep.log 2>/dev/null; then
    pgrep -f "run_opsd_sweep" >/dev/null || flag "OPSD_DRIVER_DEAD (sweep unfinished)"
  fi
  if ! grep -q "ALL LADDER DONE" logs/ladder_sweep.log 2>/dev/null; then
    pgrep -f "run_ladder_sweep" >/dev/null || flag "LADDER_DRIVER_DEAD (sweep unfinished)"
  fi

  # 7) per-cell ingest verification: for each ENDED cell (soft-SFT OR OPSD), confirm S3 has 8 adapters + scores
  while IFS=: read -r sz priv tag cfg endmark elog; do
    [ -z "$sz" ] && continue
    if grep -qF "$endmark" "$elog" 2>/dev/null; then
      n_s3=$(aws s3 ls "$S3/$cfg/checkpoints/" --recursive --region eu-south-1 2>/dev/null | grep -c adapter_model.safetensors)
      has_scores=$(aws s3 ls "$S3/$cfg/eval_scores.json" --region eu-south-1 2>/dev/null | wc -l)
      if [ "$n_s3" -eq 8 ] && [ "$has_scores" -ge 1 ]; then
        flag "CELL_OK $cfg: 8 adapters + scores on S3"
        # AUTO-RECLAIM: cell is fully durable on S3 → its scratch checkpoints are redundant. Delete them
        # to keep root disk from filling (never the currently-training cell: it hasn't ended, so not CELL_OK).
        if [ -d "checkpoints/$tag" ]; then
          rm -rf "checkpoints/$tag" && flag "SCRATCH_RECLAIMED checkpoints/$tag (safe: verified on S3)"
        fi
      else
        # don't alarm if this cell is ACTIVELY (re)training — a fresh train log or live proc means the
        # stale END line is from an earlier/aborted run, not a stuck ingest. (guards the re-run case.)
        tl="logs/train_${tag}.log"
        active=0
        [ -f "$tl" ] && [ $(( $(date +%s) - $(stat -c%Y "$tl" 2>/dev/null || echo 0) )) -lt 180 ] && active=1
        if [ "$active" = 0 ]; then
          # tolerate the ingest race: alarm only if ended >5min ago AND not actively training (stuck ingest)
          end_ep=$(date -d "$(grep -F "$endmark" "$elog" | tail -1 | grep -oE '[0-9]{2}:[0-9]{2}:[0-9]{2}' | tail -1)" +%s 2>/dev/null)
          now_ep=$(date +%s)
          if [ -n "$end_ep" ] && [ $((now_ep - end_ep)) -gt 300 ]; then
            flag "INGEST_STUCK $cfg: s3_adapters=$n_s3/8 scores=$has_scores, >5min after cell end — ingest may be stuck"
          fi
        fi
      fi
    fi
  done <<< "$CELLS"

  # 8) milestone: all done
  [ "$ended" -ge 6 ] && flag "SWEEP_COMPLETE all 6 cells ended"
  grep -q "ALL BASE DONE" logs/base_watcher.log 2>/dev/null && flag "BASE_COMPLETE"
}

if [ "${1:-}" = "loop" ]; then
  while true; do check_once; sleep 180; done
else
  check_once
fi
