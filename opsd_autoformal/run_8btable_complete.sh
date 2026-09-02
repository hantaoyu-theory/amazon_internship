#!/bin/bash
# Complete the 8B-STUDENT table: the missing self (8b<-8b) and 8b<-32b rows. Student=8B, hard-SFT.
# Reuses existing 8B/32B gold author traces. ckpts->NVMe. LOCAL results/ab_opsd/.
set -e
cd "$(dirname "$0")"
export BARE_STMT=1 PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NCCL_SOCKET_IFNAME=enp71s0 NCCL_P2P_DISABLE=0 NCCL_SHM_DISABLE=0
PY=/home/ubuntu/hantaoyu/.venv/bin/python3; ACC=/home/ubuntu/hantaoyu/.venv/bin/accelerate
M8=Qwen/Qwen3-8B; TRAIN=data/proverqa_train.json; TEST=data/proverqa_test.json
AB=results/ab_opsd; mkdir -p "$AB" logs; ts(){ date +%H:%M:%S; }
A8=$AB/ladder_author_8b_gold.jsonl; A32=$AB/ladder_author_32b_gold.jsonl
[ -s "$A8" ] && [ -s "$A32" ] || { echo "MISSING author trace(s)"; exit 1; }

shard_gen(){ local out="$1"; local logtag="$2"; shift 2; local extra=("$@")
  if [ -s "$out" ] && [ "$(wc -l <"$out")" -ge 1200 ]; then echo "[$logtag] exists"; return; fi
  echo "[$logtag] gen $(ts)"; local pids=()
  for i in $(seq 0 7); do
    CUDA_VISIBLE_DEVICES=$i $PY gen.py "${extra[@]}" --shard $i/8 --max-new 8192 --temperature 0.7 --tp 1 --gpu-mem 0.85 \
      --out ${out%.jsonl}.shard$i.jsonl > logs/${logtag}.shard$i.log 2>&1 & pids+=($!)
  done; local rc=0; for p in "${pids[@]}"; do wait $p||rc=1; done; [ $rc = 0 ]||{ echo "[$logtag] FAIL"; return 1; }
  cat ${out%.jsonl}.shard*.jsonl > $out; rm -f ${out%.jsonl}.shard*.jsonl
  echo "[$logtag] $(wc -l <$out) rows, $($PY -c "import json;r=[json.loads(l) for l in open('$out')];print(f'{100*sum(1 for x in r if x.get(chr(97)+chr(110)+chr(115)+chr(119)+chr(101)+chr(114)+chr(95)+chr(99)+chr(111)+chr(114)+chr(114)+chr(101)+chr(99)+chr(116)))/len(r):.1f}%')")"
}
train_eval(){ local tag="$1" traj="$2"; local OUT=/opt/dlami/nvme/ckpt_ladder/ckpt_$tag; rm -rf $OUT; rm -f $AB/eval_${tag}_s*.jsonl results/eval_${tag}_s*.jsonl 2>/dev/null
  echo "[$tag] train $(ts)"
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 $ACC launch --config_file accelerate.yaml --num_processes 8 --main_process_port 13499 \
    sft_train.py --model $M8 --traj $traj --no-gold-filter --lr 5e-6 --bs 1 --grad-accum 1 --max-len 8704 \
    --save-steps 50 --lora-r 64 --lora-alpha 128 --lora-targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
    --out $OUT > logs/${tag}_train.log 2>&1
  local i=0; for ck in $(ls -d $OUT/checkpoint-* 2>/dev/null|sort -t- -k2 -n); do [ -f $ck/adapter_model.safetensors ]||continue; st=$(basename $ck|sed 's/.*-//')
    CUDA_VISIBLE_DEVICES=$((i%8)) $PY eval.py --model $M8 --adapter $ck --data $TEST --tag ${tag}_s${st} --tp 1 --temperature 0 --max-new 8192 --gpu-mem 0.9 > logs/eval_${tag}_s${st}.log 2>&1 & i=$((i+1)); [ $((i%8)) = 0 ]&&wait
  done; wait; mv results/eval_${tag}_s*.jsonl $AB/ 2>/dev/null
  echo "=== [$tag] ==="; for f in $(ls $AB/eval_${tag}_s*.jsonl|sort -t s -k2 -n); do st=$(echo $f|grep -oE '_s[0-9]+'|grep -oE '[0-9]+'); $PY -c "import json;r=[json.loads(l) for l in open('$f')];print(f'  s{\"$st\":<4} {100*sum(1 for x in r if x.get(chr(97)+chr(110)+chr(115)+chr(119)+chr(101)+chr(114)+chr(95)+chr(99)+chr(111)+chr(114)+chr(114)+chr(101)+chr(99)+chr(116)))/len(r):.1f}')"; done
}
shard_gen $AB/traj_bare_selfladder_8b.jsonl    selfladder8b     --model $M8 --data $TRAIN --n 1200 --hint ladder --author-traj $A8
shard_gen $AB/traj_bare_ladder32b_gold_8b.jsonl ladder8b_from32b --model $M8 --data $TRAIN --n 1200 --hint ladder --author-traj $A32
train_eval hardsft_8bstu_selfladder $AB/traj_bare_selfladder_8b.jsonl
train_eval hardsft_8bstu_ladder32b  $AB/traj_bare_ladder32b_gold_8b.jsonl
train_eval hardsft_8bstu_author32b  $A32
echo "8BTABLE_DONE $(ts)"
