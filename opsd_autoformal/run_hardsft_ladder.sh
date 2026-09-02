#!/bin/bash
# HARD-SFT distillation of base-1.7B on one of the 3 gold-content-matched traces (BARE, 8192).
# Trace-source is the ONLY variable. All 1200 rows (--no-gold-filter). 8-GPU train, 8-way sharded eval @8192.
#   Usage: ./run_hardsft_ladder.sh <ladder|golddirect|author4b>
#     ladder     = traj_bare_ladder4b_gold_17b  (1.7B saw 4B-gold reasoning; on-distribution + 4B reasoning)
#     golddirect = traj_bare_gold8192_17b        (1.7B saw gold FOL only; on-distribution)
#     author4b   = ladder_author_4b_gold         (the 4B's own tokens; off-distribution, strongest trace 95.5%)
set -e
cd "$(dirname "$0")"
MODE="${1:?usage: <ladder|golddirect|author4b>}"
export BARE_STMT=1 PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NCCL_SOCKET_IFNAME=enp71s0 NCCL_P2P_DISABLE=0 NCCL_SHM_DISABLE=0
PY=/home/ubuntu/hantaoyu/.venv/bin/python3; ACC=/home/ubuntu/hantaoyu/.venv/bin/accelerate
M=Qwen/Qwen3-1.7B; TEST=data/proverqa_test.json
AB=results/ab_opsd; mkdir -p "$AB" logs
case "$MODE" in
  ladder)     TRAJ=$AB/traj_bare_ladder4b_gold_17b.jsonl;;
  golddirect) TRAJ=$AB/traj_bare_gold8192_17b.jsonl;;
  author4b)   TRAJ=$AB/ladder_author_4b_gold.jsonl;;
  *) echo "bad mode $MODE"; exit 1;; esac
[ -s "$TRAJ" ] || { echo "MISSING trace $TRAJ"; exit 1; }
TAG=hardsft_${MODE}_17b
OUT=$AB/ckpt_${TAG}; rm -rf "$OUT"
rm -f results/eval_${TAG}_s*.jsonl "$AB"/eval_${TAG}_s*.jsonl 2>/dev/null

echo "[$TAG] HARD-SFT on $TRAJ ($(wc -l <$TRAJ) rows, all-1200) $(date +%H:%M:%S)"
# LoRA r64/a128, lr 5e-6, all-1200, save every 50 steps for peak sweep. eff batch 8 (bs1 x ga1 x 8gpu).
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 $ACC launch --config_file accelerate.yaml --num_processes 8 --main_process_port 13491 \
  sft_train.py --model "$M" --traj "$TRAJ" --no-gold-filter \
  --lr 5e-6 --bs 1 --grad-accum 1 --max-len 8704 --save-steps 50 \
  --lora-r 64 --lora-alpha 128 \
  --lora-targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
  --out "$OUT" > logs/${TAG}_train.log 2>&1
echo "[$TAG] ckpts: $(ls -d $OUT/checkpoint-* 2>/dev/null|wc -l)"

# ---- eval every ckpt on TEST, 8192, one ckpt per GPU ----
evalone(){ local G=$1 ck=$2; [ -f "$ck/adapter_model.safetensors" ]||return; local st=$(basename $ck|sed 's/.*-//')
  CUDA_VISIBLE_DEVICES=$G $PY eval.py --model "$M" --adapter "$ck" --data "$TEST" --tag ${TAG}_s${st} \
    --tp 1 --temperature 0 --max-new 8192 --gpu-mem 0.9 > logs/eval_${TAG}_s${st}.log 2>&1; }
i=0
for ck in $(ls -d $OUT/checkpoint-* 2>/dev/null|sort -t- -k2 -n); do
  evalone $((i%8)) "$ck" & i=$((i+1)); [ $((i%8)) -eq 0 ] && wait
done; wait
mv results/eval_${TAG}_s*.jsonl "$AB/" 2>/dev/null
echo "[$TAG] DONE evals $(ls $AB/eval_${TAG}_s*.jsonl 2>/dev/null|wc -l) $(date +%H:%M:%S)"
echo "=== $TAG per-step z3 ==="
for f in $(ls $AB/eval_${TAG}_s*.jsonl 2>/dev/null | sort -t s -k2 -n); do
  st=$(echo $f|grep -oE '_s[0-9]+'|grep -oE '[0-9]+')
  $PY -c "import json;r=[json.loads(l) for l in open('$f')];print(f'  s$st {100*sum(1 for x in r if x.get(chr(97)+chr(110)+chr(115)+chr(119)+chr(101)+chr(114)+chr(95)+chr(99)+chr(111)+chr(114)+chr(114)+chr(101)+chr(99)+chr(116)))/len(r):.1f}')"
done
