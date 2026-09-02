#!/bin/bash
# THIS BOX's share of the 28-cell OLMo grid: complete base / gold / coref (the 8 cells not yet done).
# Wave 1 = all CD (sft) first — fast + proven path, and gets the disambiguating 7B->7B gold-CD early.
# Wave 2 = all OPCD (opd) — slow (~12h/cell on-policy @16384). Same driver, done-cell-skip is idempotent.
#   nohup bash overnight_olmo_mine.sh >> logs/olmo_mine.master.log 2>&1 &
set -u
cd "$(dirname "$0")"
export PRIVS="gold base_coref base" TEACHERS="7b 32b"
echo "######## MINE wave1 CD  $(date) ########"
METHODS="sft" bash run_olmo_grid.sh
echo "######## MINE wave2 OPCD $(date) ########"
METHODS="opd" bash run_olmo_grid.sh
echo "######## MINE COMPLETE $(date) ########"
