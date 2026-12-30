set -euo pipefail
source env.sh
while tmux has-session -t verifier_cal 2>/dev/null; do sleep 3; done
if ! test -e runs/anchor/recipe.json; then python fit.py --ds nltrain --ad runs/warm --n 32 --epochs 3 --out runs/anchor --lr .00012; fi
python generate.py --ds nldev --n 96 --batch 96 --ad runs/anchor --out runs/anchor.nl.jsonl --limit 352
python generate.py --ds nltrain --n 1536 --offset 32 --batch 128 --k 8 --temp .85 --ad runs/anchor --out runs/pool.jsonl --limit 352
