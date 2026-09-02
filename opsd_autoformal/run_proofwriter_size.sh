#!/bin/bash
# ProofWriter FAIR-PROTOCOL pipeline for ONE Qwen3 size — clone of run_size_full.sh with data paths pointed
# at the ProofWriter gold FOL (data/proofwriter_gold_{train,test}.json). base/SFT/DPO/OPSD-gold, then
# greedy temp-0 eval of every ckpt + base. Identical HYPERPARAMS to the ProverQA runs (bs/ga/steps/clip),
# so the ProofWriter table is directly comparable — the ONLY change is the dataset.
# Usage: ./run_proofwriter_size.sh <size> <model> <opsd_clip>   e.g. ./run_proofwriter_size.sh 4b Qwen/Qwen3-4B 1e9
set -u
SZ=$1; M=$2; CLIP=$3
PY=/home/ubuntu/hantaoyu/.venv/bin/python3
ACC=/home/ubuntu/hantaoyu/.venv/bin/accelerate
TRL=/home/ubuntu/hantaoyu/.venv/bin/trl
export PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /home/ubuntu/hantaoyu/opsd_autoformal
MAXNEW=8192
TRAIN=data/proofwriter_gold_train.json
TEST=data/proofwriter_gold_test.json
TAG=pw_${SZ}                       # 'pw_' prefix so ProofWriter results never collide with ProverQA
mkdir -p logs results
echo "===== [$TAG] PROOFWRITER FULL PIPELINE ($M) ====="

############ PHASE 0: trajectories on ProofWriter (base + privileged) ############
if [ ! -s results/traj_priv_${TAG}.jsonl ]; then
  echo "[$TAG] gen priv traj (teacher sees ProofWriter gold FOL)"
  CUDA_VISIBLE_DEVICES=0 $PY gen.py --model "$M" --data "$TRAIN" --n 1200 --privileged \
    --max-new 8192 --temperature 0.7 --tp 1 --out results/traj_priv_${TAG}.jsonl > logs/gen_priv_${TAG}.log 2>&1
fi
if [ ! -s results/traj_base_${TAG}.jsonl ]; then
  echo "[$TAG] gen base traj (student NL-only)"
  CUDA_VISIBLE_DEVICES=0 $PY gen.py --model "$M" --data "$TRAIN" --n 1200 \
    --max-new 8192 --temperature 0.7 --tp 1 --out results/traj_base_${TAG}.jsonl > logs/gen_base_${TAG}.log 2>&1
fi
echo "[$TAG] traj priv=$(wc -l <results/traj_priv_${TAG}.jsonl) base=$(wc -l <results/traj_base_${TAG}.jsonl)"

############ PHASE 1: SFT (8-GPU DP) ############
echo "[$TAG] SFT"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 $ACC launch --config_file accelerate_dp.yaml --num_processes 8 --main_process_port 13420 \
  sft_train.py --model "$M" --traj results/traj_priv_${TAG}.jsonl \
  --out checkpoints/sft_${TAG} --bs 1 --grad-accum 4 --save-steps 6 > logs/train_sft_${TAG}.log 2>&1
echo "[$TAG] SFT ckpts: $(ls -d checkpoints/sft_${TAG}/checkpoint-* 2>/dev/null|wc -l)"

############ PHASE 2: DPO (8-GPU DP) ############
echo "[$TAG] DPO"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 $ACC launch --config_file accelerate_dp.yaml --num_processes 8 --main_process_port 13421 \
  dpo_train.py --model "$M" --base-traj results/traj_base_${TAG}.jsonl --priv-traj results/traj_priv_${TAG}.jsonl \
  --out checkpoints/dpo_${TAG} --bs 1 --grad-accum 4 --save-steps 4 > logs/train_dpo_${TAG}.log 2>&1
echo "[$TAG] DPO ckpts: $(ls -d checkpoints/dpo_${TAG}/checkpoint-* 2>/dev/null|wc -l)"

############ PHASE 3: OPSD-gold (server-mode vLLM GPU7 + train GPU0-6), NOCLIP@300 ############
echo "[$TAG] OPSD-gold (server-mode, noclip@300)"
pkill -9 -f "vllm-serve" 2>/dev/null; sleep 5
CUDA_VISIBLE_DEVICES=7 setsid $TRL vllm-serve --model "$M" --port 8001 --gpu_memory_utilization 0.9 --max_model_len 9472 > logs/vllm_${TAG}.log 2>&1 < /dev/null &
for i in $(seq 1 90); do $PY -c "import requests,sys;sys.exit(0 if requests.get('http://0.0.0.0:8001/health/',timeout=4).status_code==200 else 1)" 2>/dev/null && break; sleep 10; done
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 $ACC launch --config_file accelerate.yaml --num_processes 7 --main_process_port 13400 \
  opsd_train.py --model "$M" --out checkpoints/opsd_${TAG} --data "$TRAIN" \
  --bs 1 --grad-accum 1 --max-completion 8192 --max-prompt 1280 \
  --vllm-mode server --vllm-server-port 8001 --jsd-clip "$CLIP" \
  --save-steps 25 --save-limit 20 --max-steps 300 > logs/train_opsd_${TAG}.log 2>&1
pkill -9 -f "vllm-serve" 2>/dev/null
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null|tr -d ' '); do kill -9 "$p" 2>/dev/null; done
sleep 10
echo "[$TAG] OPSD ckpts: $(ls -d checkpoints/opsd_${TAG}/checkpoint-* 2>/dev/null|wc -l)"

############ PHASE 4: greedy temp-0 eval on ProofWriter TEST, round-robin 8 GPUs ############
echo "[$TAG] EVAL sweep (all ckpts + base) on $TEST"
JOBS=()
for ck in checkpoints/opsd_${TAG}/checkpoint-*; do [ -f "$ck/adapter_model.safetensors" ]||continue; st=$(basename $ck|sed 's/checkpoint-//'); JOBS+=("opsd_${TAG}_g_s${st}|$ck"); done
for ck in checkpoints/sft_${TAG}/checkpoint-*;  do [ -f "$ck/adapter_model.safetensors" ]||continue; st=$(basename $ck|sed 's/checkpoint-//'); JOBS+=("sft_${TAG}_g_s${st}|$ck");  done
for ck in checkpoints/dpo_${TAG}/checkpoint-*;  do [ -f "$ck/adapter_model.safetensors" ]||continue; st=$(basename $ck|sed 's/checkpoint-//'); JOBS+=("dpo_${TAG}_g_s${st}|$ck");  done
JOBS+=("base_${TAG}_g|")
echo "[$TAG] ${#JOBS[@]} eval jobs"
worker(){ local G=$1 i=$1; while [ $i -lt ${#JOBS[@]} ]; do local job="${JOBS[$i]}"; local T="${job%%|*}" CK="${job##*|}"
  if [ -z "$CK" ]; then CUDA_VISIBLE_DEVICES=$G $PY eval.py --model "$M" --tag "$T" --data "$TEST" --temperature 0 --max-new $MAXNEW --gpu-mem 0.9 > logs/eval_${T}.log 2>&1
  else CUDA_VISIBLE_DEVICES=$G $PY eval.py --model "$M" --adapter "$CK" --tag "$T" --data "$TEST" --temperature 0 --max-new $MAXNEW --gpu-mem 0.9 > logs/eval_${T}.log 2>&1; fi
  i=$((i+8)); done; }
for g in 0 1 2 3 4 5 6 7; do worker $g & done; wait
echo "===== [$TAG] ALL DONE ====="
