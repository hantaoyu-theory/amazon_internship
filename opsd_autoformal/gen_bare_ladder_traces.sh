#!/bin/bash
# BARE-LADDER trace generation, DATA-PARALLEL across 8 GPUs, 8192 cap. All under results/ab_opsd/, BARE_STMT=1.
#  Stage 1: 4B author traces on 1200 TRAIN — base (NL only), gold (--privileged), vocab (--hint vocab).
#  Stage 2: 1.7B ladder-privileged traces — 1.7B sees each 4B author trace as the reference, re-derives.
# Each trace is sharded 8 ways (one gen.py per GPU, rows [i::8]) then concatenated. ~8x faster than 1-GPU.
set -e
cd "$(dirname "$0")"
export BARE_STMT=1 PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
PY=/home/ubuntu/hantaoyu/.venv/bin/python3
M4=Qwen/Qwen3-4B; M17=Qwen/Qwen3-1.7B
TRAIN=data/proverqa_train.json
AB=results/ab_opsd; mkdir -p "$AB" logs
NGPU=8; MAXNEW=8192
ts(){ date +%H:%M:%S; }

# shard_gen <out.jsonl> <logtag> <extra gen.py args...>
# runs NGPU gen.py procs (one per GPU), each on rows [i::NGPU], then concatenates shard files -> out.
shard_gen(){
  local out="$1"; local logtag="$2"; shift 2
  local extra=("$@")
  if [ -s "$out" ] && [ "$(wc -l <"$out")" -ge 1200 ]; then echo "[$logtag] exists ($(wc -l <$out))"; return; fi
  echo "[$logtag] gen (8-way shard, cap $MAXNEW) $(ts)"
  local pids=()
  for i in $(seq 0 $((NGPU-1))); do
    CUDA_VISIBLE_DEVICES=$i $PY gen.py "${extra[@]}" --shard "$i/$NGPU" \
      --max-new $MAXNEW --temperature 0.7 --tp 1 --gpu-mem 0.85 \
      --out "${out%.jsonl}.shard${i}.jsonl" > "logs/${logtag}.shard${i}.log" 2>&1 &
    pids+=($!)
  done
  local rc=0
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  [ $rc -eq 0 ] || { echo "[$logtag] a shard FAILED — see logs/${logtag}.shard*.log"; return 1; }
  cat "${out%.jsonl}".shard*.jsonl > "$out"
  rm -f "${out%.jsonl}".shard*.jsonl
  local acc=$($PY -c "import json;r=[json.loads(l) for l in open('$out')];print(f'{100*sum(1 for x in r if x.get(chr(97)+chr(110)+chr(115)+chr(119)+chr(101)+chr(114)+chr(95)+chr(99)+chr(111)+chr(114)+chr(114)+chr(101)+chr(99)+chr(116)))/len(r):.1f}%')" 2>/dev/null)
  echo "[$logtag] done $(ts): $(wc -l <$out) rows, $acc answer-correct"
}

# ---- Stage 1: 4B author traces ----
shard_gen "$AB/ladder_author_4b_base.jsonl"  author_4b_base  --model "$M4" --data "$TRAIN" --n 1200
shard_gen "$AB/ladder_author_4b_gold.jsonl"  author_4b_gold  --model "$M4" --data "$TRAIN" --n 1200 --privileged
shard_gen "$AB/ladder_author_4b_vocab.jsonl" author_4b_vocab --model "$M4" --data "$TRAIN" --n 1200 --hint vocab

# ---- Stage 2: 1.7B ladder-privileged traces (author trace shown as reference) ----
for name in base gold vocab; do
  AUTHOR="$AB/ladder_author_4b_${name}.jsonl"
  [ -s "$AUTHOR" ] || { echo "[1.7b<-$name] MISSING author $AUTHOR"; exit 1; }
  shard_gen "$AB/traj_bare_ladder4b_${name}_17b.jsonl" "ladder17b_${name}" \
    --model "$M17" --data "$TRAIN" --n 1200 --hint ladder --author-traj "$AUTHOR"
done

echo "ALL_LADDER_TRACES_DONE $(ts)"
for f in $AB/ladder_author_4b_base.jsonl $AB/ladder_author_4b_gold.jsonl $AB/ladder_author_4b_vocab.jsonl \
         $AB/traj_bare_ladder4b_base_17b.jsonl $AB/traj_bare_ladder4b_gold_17b.jsonl $AB/traj_bare_ladder4b_vocab_17b.jsonl; do
  [ -s "$f" ] && printf "  %-46s %s rows\n" "$(basename $f)" "$(wc -l <$f)"
done
