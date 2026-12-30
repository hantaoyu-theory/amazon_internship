#!/usr/bin/env bash
# One GPU, one process per seed. Re-running validates and skips completed jobs.
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
python -m supervision.substitution_rl --seed 73 "$@"
for seed in 137 293
do
    test ! -e STOP || exit 0
    python -m supervision.substitution_rl --seed "$seed" --sizes 32 64 128 256 --jobs 32.v1024 32.repeat 64.v1024 64.repeat 128.v2048
done
