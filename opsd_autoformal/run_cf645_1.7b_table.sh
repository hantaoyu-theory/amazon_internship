#!/bin/bash
# Eval the FULL 1.7B table on the CF-645 counterfactual set (faithful-translation metric).
# 5 columns x 5 authors (soft-KL for the 3 trained columns):
#   C1 model-quality   = author xB, PRIVILEGED (sees gold FOL), generate on CF-645           [gen --privileged]
#   C2 base-seeing     = 1.7B base, LADDER (sees author's gold trace), generate on CF-645     [gen --hint ladder]
#   C3 direct-sft soft = 1.7B soft-KL direct adapter (peak), bare, eval on CF-645             [eval --adapter]
#   C4 ladder     soft = 1.7B soft-KL ladder adapter (peak), bare, eval on CF-645             [eval --adapter]
#   C5 opsd       soft = 1.7B OPSD adapter (peak), bare, eval on CF-645                        [eval --adapter]
# All score answer_correct vs the CF gold_answer (solver-verified perturbed label). Report overall + committal.
set -u
cd "$(dirname "$0")"
export BARE_STMT=1 PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NCCL_SOCKET_IFNAME=enp71s0 VLLM_DISABLE_CUSTOM_ALL_REDUCE=1 VLLM_ALLREDUCE_USE_SYMM_MEM=0
PY=/home/ubuntu/hantaoyu/.venv/bin/python3
CF=data/proverqa_cf_final.json
AB=results/ab_opsd; OUT=results/cf645; mkdir -p "$OUT" logs
REG=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_proverqa_newprompt/checkpoint
region=eu-south-1
mdl(){ case "$1" in 1.7b) echo Qwen/Qwen3-1.7B;; 4b) echo Qwen/Qwen3-4B;; 8b) echo Qwen/Qwen3-8B;; 14b) echo Qwen/Qwen3-14B;; 32b) echo Qwen/Qwen3-32B;; esac; }
# peak soft-KL steps (from registry eval_scores)
declare -A SFT=( [1.7b]=400 [4b]=350 [8b]=350 [14b]=400 [32b]=300 )
declare -A LAD=( [1.7b]=400 [4b]=400 [8b]=300 [14b]=300 [32b]=400 )
declare -A OPD=( [1.7b]=200 [4b]=300 [8b]=400 [14b]=400 [32b]=125 )
ts(){ date +%H:%M:%S; }

# ---------- C1: author-xB PRIVILEGED gen on CF-645 (8-way shard where tp1 fits; 32b uses tp2) ----------
gen_priv(){ local A=$1; local M=$(mdl $A); local out=$AB/cf645_author_${A}_gold.jsonl
  [ -s "$out" ] && [ "$(wc -l <$out)" -ge 640 ] && { echo "[C1 $A] exists"; return; }
  echo "[C1 $A] privileged gen on CF-645 $(ts)"; local pids=()
  if [ "$A" = 32b ]; then
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 $PY gen.py --model "$M" --data "$CF" --n 100000 --privileged \
      --max-new 8192 --temperature 0.7 --tp 8 --gpu-mem 0.9 --out $out > logs/cf_c1_${A}.log 2>&1
  else
    for i in $(seq 0 7); do
      CUDA_VISIBLE_DEVICES=$i $PY gen.py --model "$M" --data "$CF" --n 100000 --privileged --shard $i/8 \
        --max-new 8192 --temperature 0.7 --tp 1 --gpu-mem 0.85 --out ${out%.jsonl}.sh$i.jsonl > logs/cf_c1_${A}.sh$i.log 2>&1 & pids+=($!)
    done; for p in "${pids[@]}"; do wait $p; done; cat ${out%.jsonl}.sh*.jsonl > $out; rm -f ${out%.jsonl}.sh*.jsonl
  fi
  echo "[C1 $A] $(wc -l <$out) rows $(ts)"
}
# ---------- C2: 1.7B LADDER gen on CF-645 (sees author's CF gold trace) ----------
gen_ladder(){ local A=$1; local auth=$AB/cf645_author_${A}_gold.jsonl; local out=$AB/cf645_ladder1.7b_from${A}.jsonl
  [ -s "$out" ] && [ "$(wc -l <$out)" -ge 640 ] && { echo "[C2 $A] exists"; return; }
  [ -s "$auth" ] || { echo "[C2 $A] MISSING author trace"; return 1; }
  echo "[C2 $A] 1.7B ladder gen on CF-645 (ref=author $A) $(ts)"; local pids=()
  for i in $(seq 0 7); do
    CUDA_VISIBLE_DEVICES=$i $PY gen.py --model Qwen/Qwen3-1.7B --data "$CF" --n 100000 --hint ladder --author-traj "$auth" \
      --shard $i/8 --max-new 8192 --temperature 0.7 --tp 1 --gpu-mem 0.85 --out ${out%.jsonl}.sh$i.jsonl > logs/cf_c2_${A}.sh$i.log 2>&1 & pids+=($!)
  done; for p in "${pids[@]}"; do wait $p; done; cat ${out%.jsonl}.sh*.jsonl > $out; rm -f ${out%.jsonl}.sh*.jsonl
  echo "[C2 $A] $(wc -l <$out) rows $(ts)"
}

# ===== PHASE A: privileged gens (C1 then C2), authors sequential (each is 8-GPU) =====
for A in 1.7b 4b 8b 14b 32b; do gen_priv $A; done
for A in 1.7b 4b 8b 14b 32b; do gen_ladder $A; done
# ===== PHASE B: pull all peak adapters first (serial, cheap), then eval 8-way in parallel =====
for A in 1.7b 4b 8b 14b 32b; do
  for pair in "sft ${SFT[$A]}" "ladder ${LAD[$A]}" "opd ${OPD[$A]}"; do
    set -- $pair; col=$1; step=$2; box=qwen3_1.7b_seeing_${A}_gold_${col}
    ad=/opt/dlami/nvme/ckpt_ladder/cf_${box}_s${step}; mkdir -p $ad
    [ -f "$ad/adapter_model.safetensors" ] || aws s3 cp "$REG/$box/soft/seed1/checkpoint-${step}/" "$ad/" --recursive --region $region --only-show-errors 2>/dev/null
  done
done
i=0
for A in 1.7b 4b 8b 14b 32b; do
  for pair in "sft ${SFT[$A]}" "ladder ${LAD[$A]}" "opd ${OPD[$A]}"; do
    set -- $pair; col=$1; step=$2; box=qwen3_1.7b_seeing_${A}_gold_${col}
    ad=/opt/dlami/nvme/ckpt_ladder/cf_${box}_s${step}; tag=cf645_${col}_${A}
    [ -f "$ad/adapter_model.safetensors" ] || { echo "[$tag] MISSING adapter s$step"; continue; }
    CUDA_VISIBLE_DEVICES=$((i%8)) $PY eval.py --model Qwen/Qwen3-1.7B --adapter "$ad" --data "$CF" --tag $tag \
      --tp 1 --temperature 0 --max-new 8192 --gpu-mem 0.9 > logs/${tag}.log 2>&1 &
    i=$((i+1)); [ $((i%8)) -eq 0 ] && wait
  done
done; wait
mv results/eval_cf645_*.jsonl $OUT/ 2>/dev/null
echo "CF645_1.7B_TABLE_EVAL_DONE $(ts)"
