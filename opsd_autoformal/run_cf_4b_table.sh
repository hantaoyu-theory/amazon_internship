#!/bin/bash
# Eval the 4B-student gold-privilege table on the CF-763 faithful-translation set.
# 5 columns x 4 authors {4b,8b,14b,32b} (soft-KL for the 3 trained columns):
#   C1 model-quality  = author-xB + gold on CF  (REUSE cf645_author_<A>_gold.jsonl from the 1.7B run; student-independent)
#   C2 base-seeing    = 4B base, LADDER (sees author gold trace), gen on CF
#   C3 sft   soft     = 4B soft-KL direct adapter (peak seed1), bare eval on CF
#   C4 ladder soft    = 4B soft-KL ladder adapter (peak seed1), bare eval on CF
#   C5 opsd  soft     = 4B OPSD adapter (peak seed1), bare eval on CF
# score answer_correct vs the CF gold_answer. Report overall + committal.
set -u
cd "$(dirname "$0")"
export BARE_STMT=1 PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NCCL_SOCKET_IFNAME=enp71s0 VLLM_DISABLE_CUSTOM_ALL_REDUCE=1 VLLM_ALLREDUCE_USE_SYMM_MEM=0
PY=/home/ubuntu/hantaoyu/.venv/bin/python3
CF=data/proverqa_cf_final.json; AB=results/ab_opsd; OUT=results/cf763_4b; mkdir -p "$OUT" logs
REG=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_proverqa_newprompt/checkpoint; region=eu-south-1
ts(){ date +%H:%M:%S; }
# 4B-table soft-KL peak steps (seed1)
declare -A SFT=( [4b]=400 [8b]=350 [14b]=150 [32b]=250 )
declare -A LAD=( [4b]=300 [8b]=400 [14b]=350 [32b]=350 )
declare -A OPD=( [4b]=150 [8b]=300 [14b]=300 [32b]=125 )

# ---- C2: 4B base LADDER gen on CF (sees author's gold trace) ----
for A in 4b 8b 14b 32b; do
  auth=$AB/cf645_author_${A}_gold.jsonl; out=$AB/cf763_ladder4b_from${A}.jsonl
  [ -s "$out" ] && [ "$(wc -l <$out)" -ge 750 ] && { echo "[C2 $A] exists"; continue; }
  [ -s "$auth" ] || { echo "[C2 $A] MISSING author trace"; continue; }
  echo "[C2 $A] 4B ladder gen on CF (ref=author $A) $(ts)"; pids=()
  for i in $(seq 0 7); do
    CUDA_VISIBLE_DEVICES=$i $PY gen.py --model Qwen/Qwen3-4B --data "$CF" --n 100000 --hint ladder --author-traj "$auth" \
      --shard $i/8 --max-new 8192 --temperature 0.7 --tp 1 --gpu-mem 0.85 --out ${out%.jsonl}.sh$i.jsonl > logs/cf4b_c2_${A}.sh$i.log 2>&1 & pids+=($!)
  done; for p in "${pids[@]}"; do wait $p; done; cat ${out%.jsonl}.sh*.jsonl > $out; rm -f ${out%.jsonl}.sh*.jsonl
  echo "[C2 $A] $(wc -l <$out) rows $(ts)"
done

# ---- C3/C4/C5: pull 4B soft-KL peak adapters, eval bare on CF ----
for A in 4b 8b 14b 32b; do for pair in "sft ${SFT[$A]}" "ladder ${LAD[$A]}" "opd ${OPD[$A]}"; do
  set -- $pair; col=$1; step=$2; box=qwen3_4b_seeing_${A}_gold_${col}
  ad=/opt/dlami/nvme/ckpt_ladder/cf4b_${box}_s${step}; mkdir -p $ad
  [ -f "$ad/adapter_model.safetensors" ] || aws s3 cp "$REG/$box/soft/seed1/checkpoint-${step}/" "$ad/" --recursive --region $region --only-show-errors 2>/dev/null
done; done
i=0
for A in 4b 8b 14b 32b; do for pair in "sft ${SFT[$A]}" "ladder ${LAD[$A]}" "opd ${OPD[$A]}"; do
  set -- $pair; col=$1; step=$2; box=qwen3_4b_seeing_${A}_gold_${col}
  ad=/opt/dlami/nvme/ckpt_ladder/cf4b_${box}_s${step}; tag=cf763_4b_${col}_${A}
  [ -f "$ad/adapter_model.safetensors" ] || { echo "[$tag] MISSING adapter s$step"; continue; }
  CUDA_VISIBLE_DEVICES=$((i%8)) $PY eval.py --model Qwen/Qwen3-4B --adapter "$ad" --data "$CF" --tag $tag \
    --tp 1 --temperature 0 --max-new 8192 --gpu-mem 0.9 > logs/${tag}.log 2>&1 &
  i=$((i+1)); [ $((i%8)) -eq 0 ] && wait
done; done; wait
mv results/eval_cf763_4b_*.jsonl $OUT/ 2>/dev/null
echo "CF763_4B_TABLE_DONE $(ts)"
