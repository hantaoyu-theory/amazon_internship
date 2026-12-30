#!/usr/bin/env bash
# Run this in the fresh directory made by release.py prepare.
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -d reference-designs ]]; then
    echo "Use python release.py prepare from the checkout, then run this script in that new directory." >&2
    exit 2
fi
source env.sh
export FIXED_CR=1 REPLAY_INTERVALS=1

preflight() {
    python - <<'PY'
import json
from pathlib import Path

path = Path("models/Qwen3-1.7B/revision.json")
if not path.exists():
    raise SystemExit("Run python fetch_model.py Qwen/Qwen3-1.7B first.")
assert json.loads(path.read_text())["sha"] == json.loads(Path("revisions.json").read_text())["Qwen/Qwen3-1.7B"]
from paper.faithfulness.substitution import history, solo
assert history() and len(solo.sources("proverqa")) == 150
PY
    for seed in 73 137 293; do
        python -m supervision.substitution_fixed_sft --seed "$seed" --preflight
        cmp "reference-designs/s$seed.json" "runs/substitution_fixed/s$seed/design.json"
        echo "Verified seed $seed against its saved design."
    done
    python -m unittest -q paper.faithfulness.test_substitution supervision.test_substitution_matched
}

case "${1:-}" in
    preflight) preflight ;;
    train)
        preflight
        bash supervision/run_substitution_matched.sh
        if [[ -e STOP ]]; then exit 0; fi
        python -m supervision.substitution_checkpoints --base
        ;;
    score)
        bash supervision/score_substitution_fixed.sh
        ;;
    *) echo "Use preflight, train or score." >&2; exit 2 ;;
esac
