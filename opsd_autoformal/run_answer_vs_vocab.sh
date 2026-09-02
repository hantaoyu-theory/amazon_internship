#!/bin/bash
# ANSWER-vs-VOCAB privilege comparison, authors {4b,8b,14b,32b}, measure-only (gen + z3, NO training).
# Crown-jewel dissociation test: ANSWER privilege (teacher told the verdict) inflates teacher z3-accuracy via
# a backward-rationalization SHORTCUT, but its trace transfers WORSE than VOCAB (teacher must genuinely
# translate). 4 columns:
#   A xB-vocab acc      -- z3 acc of vocab author trace   (PULLED from S3)
#   B xB-answer acc     -- z3 acc of NEW answer author trace   (gen --hint answer)
#   C 4B seeing vocab   -- 4B re-derives seeing vocab author trace   (gen --hint ladder, ref=vocab)
#   D 4B seeing answer  -- 4B re-derives seeing answer author trace  (gen --hint ladder, ref=answer)
# Prediction: B > A (teacher shortcut), C > D (vocab transfers, answer doesn't).
set -u
cd "$(dirname "$0")"
export BARE_STMT=1 PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NCCL_SOCKET_IFNAME=enp71s0 VLLM_DISABLE_CUSTOM_ALL_REDUCE=1 VLLM_ALLREDUCE_USE_SYMM_MEM=0
PY=/home/ubuntu/hantaoyu/.venv/bin/python3
TRAIN=data/proverqa_train.json; AB=results/ab_opsd; mkdir -p "$AB" logs; ts(){ date +%H:%M:%S; }
mdl(){ case "$1" in 4b) echo Qwen/Qwen3-4B;; 8b) echo Qwen/Qwen3-8B;; 14b) echo Qwen/Qwen3-14B;; 32b) echo Qwen/Qwen3-32B;; esac; }
acc(){ [ -s "$1" ] && $PY -c "import json;r=[json.loads(l) for l in open('$1')];print(f'{100*sum(1 for x in r if str(x.get(chr(97)+chr(110)+chr(115)+chr(119)+chr(101)+chr(114)+chr(95)+chr(99)+chr(111)+chr(114)+chr(114)+chr(101)+chr(99)+chr(116)))==\"True\")/len(r):.1f}')" 2>/dev/null || echo "-"; }

# 8-way tp1 shard gen (for <=14B authors + the 4B student). 32B author uses tp2 (4 shards of 2 GPUs).
shard_gen(){ local out="$1" tag="$2" tp="$3"; shift 3; local extra=("$@")
  [ -s "$out" ] && [ "$(wc -l <$out)" -ge 1190 ] && { echo "[$tag] exists $(acc $out)%"; return; }
  local pids=()
  if [ "$tp" = 2 ]; then
    for s in 0 1 2 3; do local g=$((s*2))
      CUDA_VISIBLE_DEVICES=$g,$((g+1)) $PY gen.py "${extra[@]}" --shard $s/4 --max-new 8192 --temperature 0.7 --tp 2 --gpu-mem 0.85 \
        --out ${out%.jsonl}.sh$s.jsonl > logs/${tag}.sh$s.log 2>&1 & pids+=($!)
    done
  else
    for i in $(seq 0 7); do
      CUDA_VISIBLE_DEVICES=$i $PY gen.py "${extra[@]}" --shard $i/8 --max-new 8192 --temperature 0.7 --tp 1 --gpu-mem 0.85 \
        --out ${out%.jsonl}.sh$i.jsonl > logs/${tag}.sh$i.log 2>&1 & pids+=($!)
    done
  fi
  local rc=0; for p in "${pids[@]}"; do wait $p||rc=1; done; [ $rc = 0 ]||{ echo "[$tag] FAIL"; return 1; }
  cat ${out%.jsonl}.sh*.jsonl > $out; rm -f ${out%.jsonl}.sh*.jsonl
  echo "[$tag] $(wc -l <$out) rows, acc $(acc $out)% $(ts)"
}

for A in 4b 8b 14b 32b; do
  M=$(mdl $A); ATP=1; [ "$A" = 32b ] && ATP=2
  echo "===== author $A $(ts) ====="
  VOC=$AB/ladder_author_${A}_vocab.jsonl                          # A: pulled from S3 (must exist)
  [ -s "$VOC" ] || { echo "[voc_${A}] MISSING vocab author trace (pull from S3 first)"; continue; }
  echo "[voc_${A}] (col A, from S3) acc $(acc $VOC)%"
  ANS=$AB/ladder_author_${A}_answer.jsonl                          # B: answer author (NEW)
  shard_gen "$ANS" "ans_${A}" "$ATP" --model "$M" --data "$TRAIN" --n 1200 --hint answer
  C4V=$AB/traj_bare_ladder${A}vocab_4b_seen.jsonl                  # C: 4B sees vocab (student=4B, tp1)
  shard_gen "$C4V" "c_voc_${A}" 1 --model Qwen/Qwen3-4B --data "$TRAIN" --n 1200 --hint ladder --author-traj "$VOC"
  C4A=$AB/traj_bare_ladder${A}answer_4b_seen.jsonl                 # D: 4B sees answer
  shard_gen "$C4A" "c_ans_${A}" 1 --model Qwen/Qwen3-4B --data "$TRAIN" --n 1200 --hint ladder --author-traj "$ANS"
done
echo "=== ANSWER-vs-VOCAB TABLE (teacher acc | 4B-seeing acc) ==="
printf "%-6s | %-9s %-9s | %-13s %-13s\n" author "A:vocab" "B:answer" "C:4Bsee-voc" "D:4Bsee-ans"
for A in 4b 8b 14b 32b; do
  printf "%-6s | %-9s %-9s | %-13s %-13s\n" "$A" \
    "$(acc $AB/ladder_author_${A}_vocab.jsonl)" "$(acc $AB/ladder_author_${A}_answer.jsonl)" \
    "$(acc $AB/traj_bare_ladder${A}vocab_4b_seen.jsonl)" "$(acc $AB/traj_bare_ladder${A}answer_4b_seen.jsonl)"
done
echo "ANSWER_VS_VOCAB_DONE $(ts)"
