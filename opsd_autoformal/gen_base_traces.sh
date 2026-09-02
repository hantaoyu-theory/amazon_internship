#!/bin/bash
# Generate BASE (no-hint) 1200-TRAIN traces at BARE/8192 for the sizes missing them: 1.7B, 8B, 14B, 32B.
# (4B base already exists = ladder_author_4b_base.jsonl, 70.8%.) Gen only — no training. 8-GPU sharded.
# Output: results/ab_opsd/base_train_<sz>.jsonl (1200 rows each). Reports answer-correct % per size.
set -e
cd "$(dirname "$0")"
export BARE_STMT=1 PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NCCL_SOCKET_IFNAME=enp71s0 NCCL_P2P_DISABLE=0 NCCL_SHM_DISABLE=0 VLLM_DISABLE_CUSTOM_ALL_REDUCE=1
PY=/home/ubuntu/hantaoyu/.venv/bin/python3
TRAIN=data/proverqa_train.json; AB=results/ab_opsd; mkdir -p "$AB" logs; ts(){ date +%H:%M:%S; }

shard_gen(){ local out="$1"; local logtag="$2"; local model="$3"; local tp="$4"
  if [ -s "$out" ] && [ "$(wc -l <"$out")" -ge 1200 ]; then echo "[$logtag] exists ($(wc -l <$out))"; return; fi
  local nshard=$((8/tp)); echo "[$logtag] base gen ${nshard}-way (tp=$tp) @8192 $(ts)"; local pids=()
  for s in $(seq 0 $((nshard-1))); do
    local lo=$((s*tp)); local dev=$lo; for k in $(seq 1 $((tp-1))); do dev="$dev,$((lo+k))"; done
    CUDA_VISIBLE_DEVICES=$dev $PY gen.py --model "$model" --data "$TRAIN" --n 1200 --shard "$s/$nshard" \
      --max-new 8192 --temperature 0.7 --tp $tp --gpu-mem 0.85 \
      --out "${out%.jsonl}.shard${s}.jsonl" > "logs/${logtag}.shard${s}.log" 2>&1 & pids+=($!)
  done
  local rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
  [ $rc -eq 0 ] || { echo "[$logtag] shard FAILED"; return 1; }
  cat "${out%.jsonl}".shard*.jsonl > "$out"; rm -f "${out%.jsonl}".shard*.jsonl
  echo "[$logtag] done $(ts): $(wc -l <$out) rows, $($PY -c "import json;r=[json.loads(l) for l in open('$out')];print(f'{100*sum(1 for x in r if x.get(chr(97)+chr(110)+chr(115)+chr(119)+chr(101)+chr(114)+chr(95)+chr(99)+chr(111)+chr(114)+chr(114)+chr(101)+chr(99)+chr(116)))/len(r):.1f}%')")"
}

shard_gen "$AB/base_train_1.7b.jsonl" "base_1.7b" "Qwen/Qwen3-1.7B" 1
shard_gen "$AB/base_train_8b.jsonl"   "base_8b"   "Qwen/Qwen3-8B"   1
shard_gen "$AB/base_train_14b.jsonl"  "base_14b"  "Qwen/Qwen3-14B"  1
shard_gen "$AB/base_train_32b.jsonl"  "base_32b"  "Qwen/Qwen3-32B"  2

echo "BASE_TRACES_DONE $(ts)"
echo "=== base (no-hint) 1200-train accuracies ==="
echo "  1.7B $($PY -c "import json;r=[json.loads(l) for l in open('$AB/base_train_1.7b.jsonl')];print(f'{100*sum(1 for x in r if x.get(chr(97)+chr(110)+chr(115)+chr(119)+chr(101)+chr(114)+chr(95)+chr(99)+chr(111)+chr(114)+chr(114)+chr(101)+chr(99)+chr(116)))/len(r):.1f}%')" 2>/dev/null)"
echo "  4B   70.8% (pre-existing: ladder_author_4b_base.jsonl)"
for sz in 8b 14b 32b; do
  echo "  $sz $($PY -c "import json;r=[json.loads(l) for l in open('$AB/base_train_${sz}.jsonl')];print(f'{100*sum(1 for x in r if x.get(chr(97)+chr(110)+chr(115)+chr(119)+chr(101)+chr(114)+chr(95)+chr(99)+chr(111)+chr(114)+chr(114)+chr(101)+chr(99)+chr(116)))/len(r):.1f}%')" 2>/dev/null)"
done
