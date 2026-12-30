#!/usr/bin/env bash
# Rebuild the paired reports on completed fixed-budget runs. "review" exports pending items only.
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
export FIXED_CR=1
python -m paper.faithfulness.substitution
if [[ "${1:-}" = "review" ]]; then exit; fi
python -m paper.faithfulness.substitution_audit
python -m paper.faithfulness.substitution_diagnostics
python -m paper.faithfulness.substitution_midpoints
python -m paper.faithfulness.substitution_visuals
python -m paper.faithfulness.substitution_accuracy
python -m paper.faithfulness.substitution_report
if test -f runs/substitution_fixed/initial_summary.csv; then
    python -m paper.faithfulness.substitution_catchup
fi
