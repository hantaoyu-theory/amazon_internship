#!/usr/bin/env bash
# The initial grid and two prespecified seed checks. Refinements need reviewed scores.
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
if [[ "${1:-}" == "--after-sft" ]]; then
    while tmux has-session -t fixed_sft 2>/dev/null; do sleep 3; done
fi
if [[ "${1:-}" == "--refine" ]]; then
    python -m supervision.substitution_matched --seed 73 --refine
    exit
fi
for seed in 73 137 293; do
    if test -e STOP; then exit 0; fi
    python -m supervision.substitution_fixed_sft --seed "$seed"
    if test -e STOP; then exit 0; fi
    python -m supervision.substitution_matched --seed "$seed"
done
