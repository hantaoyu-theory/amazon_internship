#!/bin/bash
# Reverse-KL (beta=1) SFT, 1.7B teacher, gold privilege — identical to the forward-KL baseline
# (gold_sft_1.7b: acc 63.1, #wrong 886, coref 149, XOR→OR 542, ⊕ret 32%) EXCEPT --beta 0->1.
set -u
cd /home/ubuntu/hantaoyu/opsd_autoformal
export BARE_STMT=1 PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NCCL_SOCKET_IFNAME=enp71s0 NCCL_P2P_DISABLE=0 NCCL_SHM_DISABLE=0
export VLLM_DISABLE_CUSTOM_ALL_REDUCE=1 VLLM_ALLREDUCE_USE_SYMM_MEM=0
PY=/home/ubuntu/hantaoyu/.venv/bin/python3; ACC=/home/ubuntu/hantaoyu/.venv/bin/accelerate
MS=Qwen/Qwen3-1.7B; TAG=revkl_gold_sft_1.7b; AB=results/iclr
OUT=/opt/dlami/nvme/ckpt_revkl/$TAG; rm -rf "$OUT"; mkdir -p /opt/dlami/nvme/ckpt_revkl logs/section2
ts(){ date +%H:%M:%S; }

echo "===== TRAIN reverse-KL (beta=1) SFT 1.7b gold $(ts) ====="
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 $ACC launch --config_file accelerate.yaml --num_processes 8 \
  --main_process_port 13499 \
  opsd_train.py --model "$MS" --data data/proverqa_train.json --no-gold-filter \
  --tier 3 --off-policy-static --static-traj results/iclr/teach_1.7b_gold.jsonl \
  --bs 1 --grad-accum 1 --max-completion 8192 --max-prompt 1536 --teacher-max-prompt 12288 \
  --jsd-clip off --beta 1.0 --temperature 0.7 --seed 1 \
  --lora-targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
  --out "$OUT" --save-steps 50 --save-limit 20 --max-steps 400 > logs/section2/${TAG}_train.log 2>&1
nck=$(ls -d "$OUT"/checkpoint-* 2>/dev/null | wc -l); echo "checkpoints: $nck $(ts)"
if [ "$nck" -lt 1 ]; then echo "FAIL TRAIN — tail:"; tail -25 logs/section2/${TAG}_train.log; exit 1; fi
echo "--- train loss trajectory (watch for NaN/divergence under reverse KL) ---"
grep -oE "'loss': [0-9.eE+-]+" logs/section2/${TAG}_train.log | tail -8

echo "===== EVAL all ckpts ProverQA-300 x8 @T=0.7 $(ts) ====="
i=0
for ck in $(ls -d "$OUT"/checkpoint-* | sort -t- -k2 -n); do
  [ -f "$ck/adapter_model.safetensors" ] || continue
  st=$(basename "$ck" | sed 's/.*-//')
  CUDA_VISIBLE_DEVICES=$((i%8)) $PY eval.py --model "$MS" --adapter "$ck" --data data/proverqa_test.json \
    --tag ${TAG}_s${st} --tp 1 --temperature 0.7 --n-samples 8 --max-new 8192 --gpu-mem 0.9 \
    > logs/section2/eval_${TAG}_s${st}.log 2>&1 & i=$((i+1)); [ $((i%8)) -eq 0 ] && wait
done; wait
mv results/eval_${TAG}_s*.jsonl results/eval_${TAG}_s*.json "$AB/" 2>/dev/null

PEAK=$($PY - "$TAG" "$AB" <<'EOF'
import json,glob,re,sys
tag,ab=sys.argv[1],sys.argv[2]; acc={}
for f in glob.glob(f"{ab}/eval_{tag}_s*.json"):
    st=int(re.search(r'_s(\d+)\.json$',f).group(1)); acc[st]=json.load(open(f))["answer_correct_mean"]
print(max(acc,key=lambda s:acc[s]) if acc else "")
EOF
)
echo "===== PEAK=step $PEAK — REVERSE-KL result vs FORWARD baseline $(ts) ====="
echo "FORWARD baseline (beta=0): acc 63.1  #wrong 886  coref 149  XOR→OR 542  ⊕ret 32%"
$PY section2_analysis.py --rollout "REVKL_gold_sft_1.7b=$AB/eval_${TAG}_s${PEAK}.jsonl"
$PY xor_readout.py --rollout revkl=$AB/eval_${TAG}_s${PEAK}.jsonl 2>&1 | tail -9
echo "===== DONE reverse-KL cell $(ts) ====="
