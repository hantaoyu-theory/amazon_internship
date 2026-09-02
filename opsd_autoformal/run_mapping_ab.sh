#!/bin/bash
# LOCAL-ONLY current-prompt A/B for the sentence->FOL MAPPING privilege. NO gate, NO S3, NO ingest.
# Usage: ./run_mapping_ab.sh <1.7b|4b> <sft|opsd>
set -u
SZ="${1:?<1.7b|4b>}"; OBJ="${2:-sft}"
cd "$(dirname "$0")"
export HF_HOME=/opt/dlami/nvme/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NCCL_SOCKET_IFNAME=enp71s0 NCCL_P2P_DISABLE=0 NCCL_SHM_DISABLE=0
PY=/home/ubuntu/hantaoyu/.venv/bin/python3; ACC=/home/ubuntu/hantaoyu/.venv/bin/accelerate
case "$SZ" in 1.7b) M="Qwen/Qwen3-1.7B";; 4b) M="Qwen/Qwen3-4B";; *) echo bad size; exit 1;; esac
TRAIN=data/proverqa_train.json; TEST=data/proverqa_test.json
AB=results/ab_map; mkdir -p "$AB" logs
TAG=abmap_${OBJ}_mapping_${SZ//./}
STATIC=$AB/traj_mapping_${SZ//./}.jsonl
# PHASE0: gen mapping trace (current prompt: NO OPSD_PROMPT_STYLE)
if [ ! -s "$STATIC" ]; then
  echo "[$TAG] gen mapping trace $(date +%H:%M:%S)"
  CUDA_VISIBLE_DEVICES=0 $PY gen.py --model "$M" --data "$TRAIN" --n 1200 --hint mapping \
    --max-new 8192 --temperature 0.7 --tp 1 --out "$STATIC" > logs/${TAG}_gen.log 2>&1
fi
[ -s "$STATIC" ] || { echo "gen FAILED"; exit 1; }
echo "[$TAG] trace rows $(wc -l <$STATIC)"
OUT=$AB/ckpt_${TAG}; rm -rf "$OUT"
if [ "$OBJ" = sft ]; then TR="--off-policy-static --static-traj $STATIC --tier 3 --hint mapping --no-gold-filter"; VL="";
else TR="--tier 3 --hint mapping --no-gold-filter"; VL="--vllm-mode colocate --gpu-mem 0.5"; fi
echo "[$TAG] train $(date +%H:%M:%S)"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 $ACC launch --config_file accelerate.yaml --num_processes 8 --main_process_port 13490 \
  opsd_train.py --model "$M" --data "$TRAIN" $TR $VL \
  --bs 1 --grad-accum 1 --max-completion 8192 --max-prompt 1280 --jsd-clip 1000000000 --beta 0.0 --temperature 1.1 \
  --lora-targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
  --out "$OUT" --save-steps 50 --save-limit 20 --max-steps 400 > logs/${TAG}_train.log 2>&1
echo "[$TAG] ckpts $(ls -d $OUT/checkpoint-* 2>/dev/null|wc -l)"
i=0
for ck in $(ls -d $OUT/checkpoint-* 2>/dev/null|sort -t- -k2 -n); do
  st=$(basename $ck|sed 's/.*-//')
  CUDA_VISIBLE_DEVICES=$((i%8)) $PY eval.py --model "$M" --adapter "$ck" --data "$TEST" --tag ${TAG}_s${st} --tp 1 --temperature 0 --max-new 8192 --gpu-mem 0.9 > logs/eval_${TAG}_s${st}.log 2>&1 &
  i=$((i+1)); [ $((i%8)) -eq 0 ] && wait
done; wait
mv results/eval_${TAG}_s*.jsonl "$AB/" 2>/dev/null
echo "[$TAG] DONE evals $(ls $AB/eval_${TAG}_s*.jsonl 2>/dev/null|wc -l) $(date +%H:%M:%S)"
