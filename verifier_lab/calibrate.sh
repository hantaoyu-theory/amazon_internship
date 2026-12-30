set -e
source env.sh
python generate.py --ds nldev --n 96 --batch 96 --ad runs/warm --out runs/warm.nl.jsonl
python fit.py --n 32 --epochs 1 --out runs/short
python generate.py --ds dev --n 96 --batch 96 --ad runs/short --out runs/short.dev.jsonl
