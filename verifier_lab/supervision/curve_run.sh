#!/usr/bin/env bash
# Regenerate the checkpoint study from the original adapters and training logs.
# Each completed stage is reused. Run this after sourcing env.sh at the repo root.
set -euo pipefail
export OMP_NUM_THREADS=1
for size in 192 768; do
  python -m supervision.curve_eval "$size" initial
  python -m supervision.curve_eval "$size" endpoints
  for arm in warm sft sft_grpo sft_opd; do
    python -m supervision.curve_train "$size" "$arm"
    python -m supervision.curve_eval "$size" "$arm"
    python -m supervision.curve_report
  done
done
python -m supervision.curve_summary
MPLBACKEND=Agg python -m supervision.curve_figure
