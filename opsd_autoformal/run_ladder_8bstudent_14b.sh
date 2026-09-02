#!/bin/bash
# 8B-STUDENT / 14B-AUTHOR 3-way hard-SFT (rung 3 of the capacity ladder). Student = 8B throughout.
# Gold content held constant; trace-source is the only variable.
#   author14b  = 8B hard-SFTs the 14B's OWN gold-privileged tokens         (copy stronger model)
#   ladder     = 8B re-derives its OWN trace seeing the 14B+gold reasoning (privilege = 14B reasoning)
#   golddirect = 8B hard-SFTs its OWN gold-privileged tokens               (no bigger model)
# golddirect trace (8B+gold) is REUSED from the 4b-8b run's author trace (ladder_author_8b_gold.jsonl).
# BARE_STMT=1, 8192, all-1200, 8-GPU sharded gen + 8-GPU train + 8192 eval. LOCAL results/ab_opsd/.
set -e
cd "$(dirname "$0")"
export BARE_STMT=1 PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NCCL_SOCKET_IFNAME=enp71s0 NCCL_P2P_DISABLE=0 NCCL_SHM_DISABLE=0
PY=/home/ubuntu/hantaoyu/.venv/bin/python3; ACC=/home/ubuntu/hantaoyu/.venv/bin/accelerate
M8=Qwen/Qwen3-8B; M14=Qwen/Qwen3-14B
TRAIN=data/proverqa_train.json; TEST=data/proverqa_test.json
AB=results/ab_opsd; mkdir -p "$AB" logs; ts(){ date +%H:%M:%S; }

shard_gen(){ local out="$1"; local logtag="$2"; shift 2; local extra=("$@")
  if [ -s "$out" ] && [ "$(wc -l <"$out")" -ge 1200 ]; then echo "[$logtag] exists ($(wc -l <$out))"; return; fi
  echo "[$logtag] gen 8-way @8192 $(ts)"; local pids=()
  for i in $(seq 0 7); do
    CUDA_VISIBLE_DEVICES=$i $PY gen.py "${extra[@]}" --shard "$i/8" --max-new 8192 --temperature 0.7 --tp 1 --gpu-mem 0.85 \
      --out "${out%.jsonl}.shard${i}.jsonl" > "logs/${logtag}.shard${i}.log" 2>&1 & pids+=($!)
  done
  local rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
  [ $rc -eq 0 ] || { echo "[$logtag] shard FAILED"; return 1; }
  cat "${out%.jsonl}".shard*.jsonl > "$out"; rm -f "${out%.jsonl}".shard*.jsonl
  echo "[$logtag] done $(ts): $(wc -l <$out) rows, $($PY -c "import json;r=[json.loads(l) for l in open('$out')];print(f'{100*sum(1 for x in r if x.get(chr(97)+chr(110)+chr(115)+chr(119)+chr(101)+chr(114)+chr(95)+chr(99)+chr(111)+chr(114)+chr(114)+chr(101)+chr(99)+chr(116)))/len(r):.1f}%')")"
}

# ---- Stage 1: 14B author trace (14B + gold) ----
AUTHOR14=$AB/ladder_author_14b_gold.jsonl
shard_gen "$AUTHOR14" "author_14b_gold" --model "$M14" --data "$TRAIN" --n 1200 --privileged

# ---- Stage 2: 8B ladder trace (8B re-derives seeing the 14B reference) ----
LAD=$AB/traj_bare_ladder14b_gold_8b.jsonl
shard_gen "$LAD" "ladder8b_from14b" --model "$M8" --data "$TRAIN" --n 1200 --hint ladder --author-traj "$AUTHOR14"

# golddirect trace (8B+gold) = the 8B author trace from the 4b-8b run
GOLDDIR=$AB/ladder_author_8b_gold.jsonl
if [ ! -s "$GOLDDIR" ]; then
  echo "[golddirect] 8B+gold trace missing — generating it (4b-8b run should have made it)"
  shard_gen "$GOLDDIR" "author_8b_gold" --model "$M8" --data "$TRAIN" --n 1200 --privileged
fi

# ---- Stage 3: hard-SFT the 3 cells (student = 8B) ----
train_eval(){ local tag="$1" traj="$2"
  local OUT=/opt/dlami/nvme/ckpt_ladder/ckpt_${tag}; rm -rf "$OUT"; rm -f "$AB"/eval_${tag}_s*.jsonl results/eval_${tag}_s*.jsonl 2>/dev/null
  echo "[$tag] HARD-SFT 8B-student on $traj ($(wc -l <$traj) rows) $(ts)"
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 $ACC launch --config_file accelerate.yaml --num_processes 8 --main_process_port 13494 \
    sft_train.py --model "$M8" --traj "$traj" --no-gold-filter \
    --lr 5e-6 --bs 1 --grad-accum 1 --max-len 8704 --save-steps 50 --lora-r 64 --lora-alpha 128 \
    --lora-targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj --out "$OUT" > logs/${tag}_train.log 2>&1
  echo "[$tag] ckpts $(ls -d $OUT/checkpoint-* 2>/dev/null|wc -l)"
  local i=0
  for ck in $(ls -d $OUT/checkpoint-* 2>/dev/null|sort -t- -k2 -n); do
    [ -f "$ck/adapter_model.safetensors" ]||continue; local st=$(basename $ck|sed 's/.*-//')
    CUDA_VISIBLE_DEVICES=$((i%8)) $PY eval.py --model "$M8" --adapter "$ck" --data "$TEST" --tag ${tag}_s${st} \
      --tp 1 --temperature 0 --max-new 8192 --gpu-mem 0.9 > logs/eval_${tag}_s${st}.log 2>&1 & i=$((i+1)); [ $((i%8)) -eq 0 ] && wait
  done; wait
  mv results/eval_${tag}_s*.jsonl "$AB/" 2>/dev/null
  echo "=== [$tag] per-step z3 ==="
  for f in $(ls $AB/eval_${tag}_s*.jsonl 2>/dev/null|sort -t s -k2 -n); do st=$(echo $f|grep -oE '_s[0-9]+'|grep -oE '[0-9]+')
    $PY -c "import json;r=[json.loads(l) for l in open('$f')];print(f'  s{\"$st\":<4} {100*sum(1 for x in r if x.get(chr(97)+chr(110)+chr(115)+chr(119)+chr(101)+chr(114)+chr(95)+chr(99)+chr(111)+chr(114)+chr(114)+chr(101)+chr(99)+chr(116)))/len(r):.1f}')"; done
}
train_eval "hardsft_8bstu_ladder14b"   "$LAD"
train_eval "hardsft_8bstu_author14b"   "$AUTHOR14"
train_eval "hardsft_8bstu_golddirect"  "$GOLDDIR"
echo "LADDER_8BSTU_14B_DONE $(ts)"
