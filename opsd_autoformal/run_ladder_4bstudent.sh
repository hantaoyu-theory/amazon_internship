#!/bin/bash
# 4B-STUDENT ladder, general author size. Student = 4B. 2 cells per author:
#   author<NB>  = 4B hard-SFTs the <NB>'s OWN gold-privileged tokens          (copy stronger model)
#   ladder      = 4B re-derives its OWN trace seeing the <NB>+gold reasoning  (privilege = <NB> reasoning)
# golddirect (4B+gold direct) is already done on inst1 (85.7) — not re-run here.
# BARE_STMT=1, 8192, all-1200, 8-GPU sharded gen + 8-GPU train + 8192 eval. ckpts -> NVMe. LOCAL results/ab_opsd/.
#   Usage: ./run_ladder_4bstudent.sh <14b|32b>
set -e
cd "$(dirname "$0")"
SZ="${1:?usage: <14b|32b>}"
case "$SZ" in
  14b) AM=Qwen/Qwen3-14B; GENTP=1;;
  32b) AM=Qwen/Qwen3-32B; GENTP=2;;   # 32B needs tensor-parallel gen (64GB bf16)
  *) echo "bad author size $SZ (14b|32b)"; exit 1;; esac
export BARE_STMT=1 PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NCCL_SOCKET_IFNAME=enp71s0 NCCL_P2P_DISABLE=0 NCCL_SHM_DISABLE=0 VLLM_DISABLE_CUSTOM_ALL_REDUCE=1
PY=/home/ubuntu/hantaoyu/.venv/bin/python3; ACC=/home/ubuntu/hantaoyu/.venv/bin/accelerate
M4=Qwen/Qwen3-4B; TRAIN=data/proverqa_train.json; TEST=data/proverqa_test.json
AB=results/ab_opsd; mkdir -p "$AB" logs; ts(){ date +%H:%M:%S; }

# sharded gen: NGPU/GENTP shards each using GENTP GPUs (so 32B tp=2 -> 4 shards of 2 GPUs).
shard_gen(){ local out="$1"; local logtag="$2"; local tp="$3"; shift 3; local extra=("$@")
  if [ -s "$out" ] && [ "$(wc -l <"$out")" -ge 1200 ]; then echo "[$logtag] exists ($(wc -l <$out))"; return; fi
  local nshard=$((8/tp)); echo "[$logtag] gen ${nshard}-way (tp=$tp) @8192 $(ts)"; local pids=()
  for s in $(seq 0 $((nshard-1))); do
    local lo=$((s*tp)); local dev=$lo; for k in $(seq 1 $((tp-1))); do dev="$dev,$((lo+k))"; done
    CUDA_VISIBLE_DEVICES=$dev $PY gen.py "${extra[@]}" --shard "$s/$nshard" --max-new 8192 --temperature 0.7 \
      --tp $tp --gpu-mem 0.85 --out "${out%.jsonl}.shard${s}.jsonl" > "logs/${logtag}.shard${s}.log" 2>&1 & pids+=($!)
  done
  local rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
  [ $rc -eq 0 ] || { echo "[$logtag] shard FAILED"; return 1; }
  cat "${out%.jsonl}".shard*.jsonl > "$out"; rm -f "${out%.jsonl}".shard*.jsonl
  echo "[$logtag] done $(ts): $(wc -l <$out) rows, $($PY -c "import json;r=[json.loads(l) for l in open('$out')];print(f'{100*sum(1 for x in r if x.get(chr(97)+chr(110)+chr(115)+chr(119)+chr(101)+chr(114)+chr(95)+chr(99)+chr(111)+chr(114)+chr(114)+chr(101)+chr(99)+chr(116)))/len(r):.1f}%')")"
}

# ---- Stage 1: <NB> author trace (<NB> + gold). 14B tp=1 (8 shards); 32B tp=2 (4 shards). ----
AUTHOR=$AB/ladder_author_${SZ}_gold.jsonl
shard_gen "$AUTHOR" "author_${SZ}_gold" "$GENTP" --model "$AM" --data "$TRAIN" --n 1200 --privileged

# ---- Stage 2: 4B ladder trace (4B re-derives seeing the <NB> reference). 4B is small -> tp=1, 8 shards. ----
LAD=$AB/traj_bare_ladder${SZ}_gold_4b.jsonl
shard_gen "$LAD" "ladder4b_from${SZ}" 1 --model "$M4" --data "$TRAIN" --n 1200 --hint ladder --author-traj "$AUTHOR"

# ---- Stage 3: hard-SFT the 2 cells (student = 4B) ----
train_eval(){ local tag="$1" traj="$2"
  local OUT=/opt/dlami/nvme/ckpt_ladder/ckpt_${tag}; rm -rf "$OUT"; rm -f "$AB"/eval_${tag}_s*.jsonl results/eval_${tag}_s*.jsonl 2>/dev/null
  echo "[$tag] HARD-SFT 4B-student on $traj ($(wc -l <$traj) rows) $(ts)"
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 $ACC launch --config_file accelerate.yaml --num_processes 8 --main_process_port 13496 \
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
train_eval "hardsft_4bstu_ladder${SZ}"   "$LAD"
train_eval "hardsft_4bstu_author${SZ}"   "$AUTHOR"
echo "LADDER_4BSTU_${SZ}_DONE $(ts)"
