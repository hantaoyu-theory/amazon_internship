#!/bin/bash
# LOCAL-ONLY BARE-prompt A/B (BARE_STMT=1: orig SYSTEM guardrail + bare-statement question).
# NO S3 / NO registry / NO ingest — all under results/ab_opsd/. Everything tagged v2 so it never
# reuses the older-prompt traces/ckpts already in ab_opsd/.
# Usage: ./run_opsd_prompt_ab.sh <sft|opsd> <1.7b|4b|8b|14b> <gold|skeleton|mapping>
#   sft  = off-policy soft-KL on a v2-prompt privileged trace (regenerated with the gate).
#   opsd = on-policy: student rolls out live (NL-only), teacher conditioned on privilege via collator.
set -u
OBJ="${1:?usage: <sft|opsd> <1.7b|4b|8b|14b> <gold|skeleton|mapping>}"; SZ="${2:?need size}"; PRIV="${3:?need priv}"
cd "$(dirname "$0")"
export BARE_STMT=1                                # <<< the gate: BARE prompt (orig SYSTEM guardrail + bare-statement question)
export PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH # <<< vLLM 0.11 torch.compile needs `ninja` on PATH
export HF_HOME=/opt/dlami/nvme/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NCCL_SOCKET_IFNAME=enp71s0 NCCL_P2P_DISABLE=0 NCCL_SHM_DISABLE=0
PY=/home/ubuntu/hantaoyu/.venv/bin/python3; ACC=/home/ubuntu/hantaoyu/.venv/bin/accelerate
case "$SZ" in
  1.7b) M="Qwen/Qwen3-1.7B";  GMEM=0.5;;
  4b)   M="Qwen/Qwen3-4B";    GMEM=0.5;;
  8b)   M="Qwen/Qwen3-8B";    GMEM=0.45;;
  14b)  M="Qwen/Qwen3-14B";   GMEM=0.40;;
  *) echo "bad size $SZ"; exit 1;; esac
case "$PRIV" in
  gold)     HINT_ARG="";;
  skeleton) HINT_ARG="--hint skeleton";;
  vocab)    HINT_ARG="--hint vocab";;
  mapping)  HINT_ARG="--hint mapping";;
  *) echo "bad priv $PRIV (gold|skeleton|vocab|mapping)"; exit 1;; esac
TRAIN=data/proverqa_train.json; TEST=data/proverqa_test.json
AB=results/ab_opsd; mkdir -p "$AB" logs
TAG=abbare_${OBJ}_${PRIV}_${SZ//./}   # v2 prompt; e.g. abbare_sft_gold_17b
OUT=$AB/ckpt_${TAG}; rm -rf "$OUT"

if [ "$OBJ" = sft ]; then
  # ---- off-policy soft-SFT: need a v2-PROMPT privileged trace (regenerate; never reuse old) ----
  case "$PRIV" in gold) GENFLAG="--privileged";; skeleton) GENFLAG="--hint skeleton";; vocab) GENFLAG="--hint vocab";; mapping) GENFLAG="--hint mapping";; esac
  STATIC=$AB/traj_bare_${OBJ}_${PRIV}_${SZ//./}.jsonl
  if [ ! -s "$STATIC" ]; then
    echo "[$TAG] gen NEW-PROMPT priv trace $(date +%H:%M:%S)"
    CUDA_VISIBLE_DEVICES=0 $PY gen.py --model "$M" --data "$TRAIN" --n 1200 $GENFLAG \
      --max-new 8192 --temperature 0.7 --tp 1 --out "$STATIC" > logs/${TAG}_gen.log 2>&1
  fi
  [ -s "$STATIC" ] || { echo "[$TAG] gen FAILED"; exit 1; }
  echo "[$TAG] trace rows: $(wc -l <$STATIC)"
  TRAIN_ARGS="--off-policy-static --static-traj $STATIC --tier 3 $HINT_ARG --no-gold-filter"
  VLLM_ARGS=""     # soft-SFT needs no generation
else
  # ---- on-policy OPSD: no static trace; student rolls out live, teacher sees privilege (collator) ----
  TRAIN_ARGS="--tier 3 $HINT_ARG --no-gold-filter"
  VLLM_ARGS="--vllm-mode colocate --gpu-mem $GMEM"
fi

echo "[$TAG] TRAIN ($OBJ, OPSD-style prompts): $TRAIN_ARGS $VLLM_ARGS $(date +%H:%M:%S)"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 $ACC launch --config_file accelerate.yaml --num_processes 8 --main_process_port 13489 \
  opsd_train.py --model "$M" --data "$TRAIN" $TRAIN_ARGS $VLLM_ARGS \
  --bs 1 --grad-accum 1 --max-completion 8192 --max-prompt 1280 \
  --jsd-clip 1000000000 --beta 0.0 --temperature 1.1 \
  --lora-targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
  --out "$OUT" --save-steps 50 --save-limit 20 --max-steps 400 > logs/${TAG}_train.log 2>&1
echo "[$TAG] ckpts: $(ls -d $OUT/checkpoint-* 2>/dev/null|wc -l)"

# ---- eval each ckpt on TEST (OPSD-style eval prompt via gate). Local only. ----
evalone(){ local G0=$1 ck=$2; [ -f "$ck/adapter_model.safetensors" ]||return; local st=$(basename $ck|sed 's/.*-//')
  CUDA_VISIBLE_DEVICES=$G0 $PY eval.py --model "$M" --adapter "$ck" --data "$TEST" --tag ${TAG}_s${st} \
    --tp 1 --temperature 0 --max-new 8192 --gpu-mem 0.9 > logs/eval_${TAG}_s${st}.log 2>&1; }
i=0
for ck in $(ls -d $OUT/checkpoint-* 2>/dev/null|sort -t- -k2 -n); do
  evalone $((i%8)) "$ck" & i=$((i+1)); [ $((i%8)) -eq 0 ] && wait
done; wait
mv results/eval_${TAG}_s*.jsonl "$AB/" 2>/dev/null
echo "[$TAG] DONE — evals: $(ls $AB/eval_${TAG}_s*.jsonl 2>/dev/null|wc -l) $(date +%H:%M:%S)"
