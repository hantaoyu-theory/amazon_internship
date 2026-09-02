#!/bin/bash
# ============================================================================================
# Ministral-3 the-4-cells driver, 1-GPU-per-cell PLAIN python (NO accelerate/DeepSpeed).
# WHY: 8-way accelerate+DeepSpeed SIGSEGVs at import in this cu129-vLLM/torch-2.11/ds-0.19.5 stack
# (all 8 ranks crash importing trl.experimental.gold->vllm concurrently). Plain single-process python
# opsd_train.py is VALIDATED (CD loss 0.30, OPCD loss 0.81, adapters saved). We recover the 8-way
# effective batch (bs1 x 8 ranks) with --grad-accum 8 on one GPU. Cells run in PARALLEL across GPUs.
#   TRAIN:  nohup bash run_ministral_1gpu.sh train  > logs/1gpu.train.master.log 2>&1 &
#   EVAL:   bash run_ministral_1gpu.sh eval          (after training; 8-GPU sharded per cell)
# ============================================================================================
set -u
cd "$(dirname "$0")"
VENV=/home/ubuntu/hantaoyu/.venv_olmo
export PATH=$VENV/bin:$PATH HF_HOME=/opt/dlami/nvme/hf_cache BARE_STMT=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 VLLM_USE_V1=1
PY=$VENV/bin/python3
M3B=mistralai/Ministral-3-3B-Reasoning-2512
M8B=mistralai/Ministral-3-8B-Reasoning-2512
CK=/opt/dlami/nvme/ckpt_iclr_ministral3
AB=results/iclr_ministral3
LT=q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj
TEST=data/proverqa_test.json
COMMON="--model $M3B --data data/proverqa_train.json --no-gold-filter --teacher-model-path $M8B \
  --bs 1 --grad-accum 8 --max-completion 8192 --max-prompt 1536 --teacher-max-prompt 12288 \
  --jsd-clip off --beta 0.0 --temperature 0.7 --seed 1 --lora-targets $LT \
  --save-steps 50 --save-limit 20 --max-steps 400"
mkdir -p logs "$CK" "$AB" /opt/dlami/nvme/vcache_1gpu
ts(){ date +'%H:%M:%S'; }

# cell registry: tag -> gpu, and the cell-specific opsd_train flags. base_coref + gold, sft(CD) + opd(OPCD).
declare -A GPU FLAGS
GPU[base_coref_sft]=0; FLAGS[base_coref_sft]="--hint base_coref --off-policy-static --static-traj $AB/teach_8b_base_coref.jsonl"
GPU[gold_sft]=1;       FLAGS[gold_sft]="--tier 3 --off-policy-static --static-traj $AB/teach_8b_gold.jsonl"
GPU[base_coref_opd]=2; FLAGS[base_coref_opd]="--hint base_coref --gpu-mem 0.25 --vllm-mode colocate"
GPU[gold_opd]=3;       FLAGS[gold_opd]="--tier 3 --gpu-mem 0.25 --vllm-mode colocate"
CELLS="base_coref_sft gold_sft base_coref_opd gold_opd"

if [ "${1:-train}" = train ]; then
  echo "###### Ministral 1-GPU TRAIN start $(ts) — cells: $CELLS ######"
  for c in $CELLS; do
    tag=ministral3_3b_seeing_8b_${c}
    echo "  [train] $c -> GPU${GPU[$c]}  $(ts)"
    CUDA_VISIBLE_DEVICES=${GPU[$c]} VLLM_CACHE_ROOT=/opt/dlami/nvme/vcache_1gpu/$c \
      nohup $PY opsd_train.py $COMMON ${FLAGS[$c]} --out $CK/$tag > logs/1gpu_${c}_train.log 2>&1 &
    sleep 40   # stagger: dodge concurrent vLLM/model-load cache contention
  done
  echo "  all 4 launched; waiting $(ts)"; wait
  echo "###### TRAIN COMPLETE $(ts) ######"
  for c in $CELLS; do
    tag=ministral3_3b_seeing_8b_${c}; n=$(ls -d $CK/$tag/checkpoint-* 2>/dev/null | wc -l)
    echo "  $c: $n checkpoints"
  done
elif [ "$1" = eval ]; then
  # eval each cell's checkpoints on ProverQA-300 x8, one GPU per (checkpoint) via round-robin over 8 GPUs.
  echo "###### Ministral 1-GPU EVAL start $(ts) ######"
  i=0
  for c in $CELLS; do
    tag=ministral3_3b_seeing_8b_${c}
    for ck in $(ls -d $CK/$tag/checkpoint-* 2>/dev/null | sort -t- -k2 -n); do
      [ -f "$ck/adapter_model.safetensors" ] || continue
      st=$(basename "$ck" | sed 's/.*-//'); g=$((i%8))
      CUDA_VISIBLE_DEVICES=$g VLLM_CACHE_ROOT=/opt/dlami/nvme/vcache_1gpu/ev_${c}_$st \
        nohup $PY eval.py --model $M3B --adapter "$ck" --data $TEST --tag ${tag}_s${st} \
        --tp 1 --temperature 0.7 --n-samples 8 --max-new 8192 --gpu-mem 0.9 \
        > logs/1gpu_eval_${c}_s${st}.log 2>&1 &
      i=$((i+1)); [ $((i%8)) -eq 0 ] && wait
    done
  done
  wait
  mv results/eval_ministral3_3b_seeing_8b_*_s*.jsonl results/eval_ministral3_3b_seeing_8b_*_s*.json "$AB/" 2>/dev/null
  echo "###### EVAL COMPLETE $(ts) ######"
fi
