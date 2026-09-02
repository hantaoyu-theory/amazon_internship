#!/bin/bash
# 4B-STUDENT / 8B-AUTHOR 3-way hard-SFT (one rung up from the 1.7B/4B experiment).
# Student = 4B throughout. Gold content held constant; trace-source is the only variable.
#   author8b   = 4B hard-SFTs the 8B's OWN gold-privileged tokens         (copy stronger model)
#   ladder     = 4B re-derives its OWN trace seeing the 8B+gold reasoning (privilege = 8B reasoning)
#   golddirect = 4B hard-SFTs its OWN gold-privileged tokens              (no bigger model) [trace already exists]
# BARE_STMT=1, 8192, all-1200, 8-GPU sharded gen + 8-GPU train + 8192 eval. LOCAL results/ab_opsd/.
set -e
cd "$(dirname "$0")"
export BARE_STMT=1 PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NCCL_SOCKET_IFNAME=enp71s0 NCCL_P2P_DISABLE=0 NCCL_SHM_DISABLE=0
PY=/home/ubuntu/hantaoyu/.venv/bin/python3; ACC=/home/ubuntu/hantaoyu/.venv/bin/accelerate
M4=Qwen/Qwen3-4B; M8=Qwen/Qwen3-8B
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

# ---- Stage 1: 8B author trace (8B + gold) ----
AUTHOR8=$AB/ladder_author_8b_gold.jsonl
shard_gen "$AUTHOR8" "author_8b_gold" --model "$M8" --data "$TRAIN" --n 1200 --privileged

# ---- Stage 2: 4B ladder trace (4B re-derives seeing the 8B reference) ----
LAD=$AB/traj_bare_ladder8b_gold_4b.jsonl
shard_gen "$LAD" "ladder4b_from8b" --model "$M4" --data "$TRAIN" --n 1200 --hint ladder --author-traj "$AUTHOR8"

# golddirect trace (4B+gold) already exists from the 1.7B experiment's author generation:
GOLDDIR=$AB/ladder_author_4b_gold.jsonl
[ -s "$GOLDDIR" ] || { echo "MISSING golddirect trace $GOLDDIR"; exit 1; }

# ---- Stage 3: hard-SFT the 3 cells (student = 4B) ----
train_eval(){ local tag="$1" traj="$2"
  local OUT=/opt/dlami/nvme/ckpt_ladder/ckpt_${tag}; rm -rf "$OUT"; rm -f "$AB"/eval_${tag}_s*.jsonl results/eval_${tag}_s*.jsonl 2>/dev/null
  echo "[$tag] HARD-SFT 4B-student on $traj ($(wc -l <$traj) rows) $(ts)"
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 $ACC launch --config_file accelerate.yaml --num_processes 8 --main_process_port 13493 \
    sft_train.py --model "$M4" --traj "$traj" --no-gold-filter \
    --lr 5e-6 --bs 1 --grad-accum 1 --max-len 8704 --save-steps 50 --lora-r 64 --lora-alpha 128 \
    --lora-targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj --out "$OUT" > logs/${tag}_train.log 2>&1
  echo "[$tag] ckpts $(ls -d $OUT/checkpoint-* 2>/dev/null|wc -l)"
  local i=0
  for ck in $(ls -d $OUT/checkpoint-* 2>/dev/null|sort -t- -k2 -n); do
    [ -f "$ck/adapter_model.safetensors" ]||continue; local st=$(basename $ck|sed 's/.*-//')
    CUDA_VISIBLE_DEVICES=$((i%8)) $PY eval.py --model "$M4" --adapter "$ck" --data "$TEST" --tag ${tag}_s${st} \
      --tp 1 --temperature 0 --max-new 8192 --gpu-mem 0.9 > logs/eval_${tag}_s${st}.log 2>&1 & i=$((i+1)); [ $((i%8)) -eq 0 ] && wait
  done; wait
  mv results/eval_${tag}_s*.jsonl "$AB/" 2>/dev/null
  echo "=== [$tag] per-step z3 ==="
  for f in $(ls $AB/eval_${tag}_s*.jsonl 2>/dev/null|sort -t s -k2 -n); do st=$(echo $f|grep -oE '_s[0-9]+'|grep -oE '[0-9]+')
    $PY -c "import json;r=[json.loads(l) for l in open('$f')];print(f'  s{\"$st\":<4} {100*sum(1 for x in r if x.get(chr(97)+chr(110)+chr(115)+chr(119)+chr(101)+chr(114)+chr(95)+chr(99)+chr(111)+chr(114)+chr(114)+chr(101)+chr(99)+chr(116)))/len(r):.1f}')"; done
}
train_eval "hardsft_4bstu_ladder8b"   "$LAD"
train_eval "hardsft_4bstu_author8b"   "$AUTHOR8"
train_eval "hardsft_4bstu_golddirect" "$GOLDDIR"
echo "LADDER_4BSTU_8B_DONE $(ts)"
