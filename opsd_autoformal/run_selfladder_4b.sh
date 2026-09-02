#!/bin/bash
# 4B SELF-LADDER: 4B re-derives seeing its OWN 4B+gold trace as reference, then hard-SFT (student=4B).
# Fills 4B-table: base-after-seeing (self-ladder TRACE acc) + ladder (self-ladder STUDENT peak).
set -e; cd "$(dirname "$0")"
export BARE_STMT=1 PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 NCCL_SOCKET_IFNAME=enp71s0
PY=/home/ubuntu/hantaoyu/.venv/bin/python3; ACC=/home/ubuntu/hantaoyu/.venv/bin/accelerate
M4=Qwen/Qwen3-4B; TRAIN=data/proverqa_train.json; TEST=data/proverqa_test.json
AB=results/ab_opsd; ts(){ date +%H:%M:%S; }
AUTHOR=$AB/ladder_author_4b_gold.jsonl; LAD=$AB/traj_bare_selfladder_4b.jsonl
# Stage 1: 4B self-ladder trace (8-way shard)
if [ ! -s "$LAD" ] || [ "$(wc -l <$LAD 2>/dev/null)" -lt 1200 ]; then
  echo "[selfladder4b] gen $(ts)"; pids=()
  for i in $(seq 0 7); do
    CUDA_VISIBLE_DEVICES=$i $PY gen.py --model $M4 --data $TRAIN --n 1200 --hint ladder --author-traj "$AUTHOR" \
      --shard $i/8 --max-new 8192 --temperature 0.7 --tp 1 --gpu-mem 0.85 \
      --out ${LAD%.jsonl}.shard$i.jsonl > logs/selfladder4b.shard$i.log 2>&1 & pids+=($!)
  done; rc=0; for p in "${pids[@]}"; do wait $p||rc=1; done; [ $rc = 0 ]||{ echo FAIL; exit 1; }
  cat ${LAD%.jsonl}.shard*.jsonl > $LAD; rm -f ${LAD%.jsonl}.shard*.jsonl
fi
echo "[selfladder4b] trace $(wc -l <$LAD) rows, $($PY -c "import json;r=[json.loads(l) for l in open('$LAD')];print(f'{100*sum(1 for x in r if x.get(chr(97)+chr(110)+chr(115)+chr(119)+chr(101)+chr(114)+chr(95)+chr(99)+chr(111)+chr(114)+chr(114)+chr(101)+chr(99)+chr(116)))/len(r):.1f}%')")"
# Stage 2: hard-SFT 4B on it
tag=hardsft_4bstu_selfladder; OUT=/opt/dlami/nvme/ckpt_ladder/ckpt_$tag; rm -rf $OUT; rm -f $AB/eval_${tag}_s*.jsonl results/eval_${tag}_s*.jsonl 2>/dev/null
echo "[$tag] train $(ts)"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 $ACC launch --config_file accelerate.yaml --num_processes 8 --main_process_port 13497 \
  sft_train.py --model $M4 --traj $LAD --no-gold-filter --lr 5e-6 --bs 1 --grad-accum 1 --max-len 8704 \
  --save-steps 50 --lora-r 64 --lora-alpha 128 --lora-targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
  --out $OUT > logs/${tag}_train.log 2>&1
i=0; for ck in $(ls -d $OUT/checkpoint-* 2>/dev/null|sort -t- -k2 -n); do
  [ -f $ck/adapter_model.safetensors ]||continue; st=$(basename $ck|sed 's/.*-//')
  CUDA_VISIBLE_DEVICES=$((i%8)) $PY eval.py --model $M4 --adapter $ck --data $TEST --tag ${tag}_s${st} --tp 1 --temperature 0 --max-new 8192 --gpu-mem 0.9 > logs/eval_${tag}_s${st}.log 2>&1 & i=$((i+1)); [ $((i%8)) = 0 ]&&wait
done; wait
mv results/eval_${tag}_s*.jsonl $AB/ 2>/dev/null
echo "=== [$tag] per-step ==="; for f in $(ls $AB/eval_${tag}_s*.jsonl|sort -t s -k2 -n); do st=$(echo $f|grep -oE '_s[0-9]+'|grep -oE '[0-9]+'); $PY -c "import json;r=[json.loads(l) for l in open('$f')];print(f'  s{\"$st\":<4} {100*sum(1 for x in r if x.get(chr(97)+chr(110)+chr(115)+chr(119)+chr(101)+chr(114)+chr(95)+chr(99)+chr(111)+chr(114)+chr(114)+chr(101)+chr(99)+chr(116)))/len(r):.1f}')"; done
echo "SELFLADDER4B_DONE $(ts)"
