#!/bin/bash
# SELF-LADDER baseline (1.7B student): the AUTHOR is the student's OWN base+gold trace (not a bigger model).
# Isolates whether the ladder gain is the bigger-author's CAPABILITY or just the 2-pass "see a gold
# derivation, then re-derive" PROCEDURE. author size == student size (1.7B).
#   self-ladder = 1.7B re-derives seeing its OWN 1.7B+gold derivation as reference, then hard-SFT that trace.
# Reference = traj_bare_gold8192_17b.jsonl (the 1.7B base+gold FULL trace = reasoning+FOL = golddirect trace).
# BARE_STMT=1, 8192, all-1200, 8-GPU sharded gen + 8-GPU train + 8192 eval. ckpts -> NVMe. LOCAL results/ab_opsd/.
set -e
cd "$(dirname "$0")"
export BARE_STMT=1 PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NCCL_SOCKET_IFNAME=enp71s0 NCCL_P2P_DISABLE=0 NCCL_SHM_DISABLE=0
PY=/home/ubuntu/hantaoyu/.venv/bin/python3; ACC=/home/ubuntu/hantaoyu/.venv/bin/accelerate
M17=Qwen/Qwen3-1.7B; TRAIN=data/proverqa_train.json; TEST=data/proverqa_test.json
AB=results/ab_opsd; mkdir -p "$AB" logs; ts(){ date +%H:%M:%S; }
AUTHOR=$AB/traj_bare_gold8192_17b.jsonl   # 1.7B base+gold full trace (self author)
[ -s "$AUTHOR" ] || { echo "MISSING self-author trace $AUTHOR"; exit 1; }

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

# ---- Stage 1: 1.7B self-ladder trace (1.7B re-derives seeing its OWN 1.7B+gold derivation) ----
LAD=$AB/traj_bare_selfladder_17b.jsonl
shard_gen "$LAD" "selfladder17b" --model "$M17" --data "$TRAIN" --n 1200 --hint ladder --author-traj "$AUTHOR"

# ---- Stage 2: hard-SFT the self-ladder trace (student = 1.7B) ----
tag=hardsft_selfladder_17b
OUT=/opt/dlami/nvme/ckpt_ladder/ckpt_${tag}; rm -rf "$OUT"; rm -f "$AB"/eval_${tag}_s*.jsonl results/eval_${tag}_s*.jsonl 2>/dev/null
echo "[$tag] HARD-SFT 1.7B-student on $LAD ($(wc -l <$LAD) rows) $(ts)"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 $ACC launch --config_file accelerate.yaml --num_processes 8 --main_process_port 13495 \
  sft_train.py --model "$M17" --traj "$LAD" --no-gold-filter \
  --lr 5e-6 --bs 1 --grad-accum 1 --max-len 8704 --save-steps 50 --lora-r 64 --lora-alpha 128 \
  --lora-targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj --out "$OUT" > logs/${tag}_train.log 2>&1
echo "[$tag] ckpts $(ls -d $OUT/checkpoint-* 2>/dev/null|wc -l)"
i=0
for ck in $(ls -d $OUT/checkpoint-* 2>/dev/null|sort -t- -k2 -n); do
  [ -f "$ck/adapter_model.safetensors" ]||continue; st=$(basename $ck|sed 's/.*-//')
  CUDA_VISIBLE_DEVICES=$((i%8)) $PY eval.py --model "$M17" --adapter "$ck" --data "$TEST" --tag ${tag}_s${st} \
    --tp 1 --temperature 0 --max-new 8192 --gpu-mem 0.9 > logs/eval_${tag}_s${st}.log 2>&1 & i=$((i+1)); [ $((i%8)) -eq 0 ] && wait
done; wait
mv results/eval_${tag}_s*.jsonl "$AB/" 2>/dev/null
echo "=== [$tag] per-step z3 ==="
for f in $(ls $AB/eval_${tag}_s*.jsonl 2>/dev/null|sort -t s -k2 -n); do st=$(echo $f|grep -oE '_s[0-9]+'|grep -oE '[0-9]+')
  $PY -c "import json;r=[json.loads(l) for l in open('$f')];print(f'  s{\"$st\":<4} {100*sum(1 for x in r if x.get(chr(97)+chr(110)+chr(115)+chr(119)+chr(101)+chr(114)+chr(95)+chr(99)+chr(111)+chr(114)+chr(114)+chr(101)+chr(99)+chr(116)))/len(r):.1f}')"; done
echo "SELFLADDER_17B_DONE $(ts)"
