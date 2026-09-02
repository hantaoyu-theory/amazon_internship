#!/bin/bash
# Fire priv-base eval once OPSD-mapping is genuinely finished (8 eval files) AND GPUs are free.
# Gates on the REAL completion artifact (file count), not a shared log marker (which caused the
# earlier premature-fire collision). Corrected pgrep pattern (anchored to real training scripts).
cd "$(dirname "$0")"
while true; do
  DONE=$(ls results/ab_map/eval_abmap_opsd_mapping_17b_s*.jsonl 2>/dev/null | wc -l)
  if [ "$DONE" -ge 8 ]; then
    if ! pgrep -f "python3?[^|]*(opsd_train|eval|gen)\.py|accelerate.*launch" >/dev/null 2>&1; then
      echo "[queue_privbase] OPSD-mapping done ($DONE evals) + GPUs free -> launching priv-base $(date +%H:%M:%S)"
      bash run_privbase_eval.sh 1.7b > logs/privbase_run.log 2>&1
      echo "[queue_privbase] priv-base DONE $(date +%H:%M:%S)"
      break
    fi
  fi
  sleep 60
done
