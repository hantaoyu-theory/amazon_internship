#!/bin/bash
# SOFT-KL SFT (off-policy), 1.7B student, cross-model teacher = frozen AUTHOR + gold (tier-3).
# Two cells per author A, the objective-axis siblings of the hard-CE capacity cells:
#   softkl_direct_${A}_17b  <- author-A gold tokens         (hard sib = directsft column)
#   softkl_ladder_${A}_17b  <- 1.7B re-derivation seeing A  (hard sib = ladder column)
# Teacher = frozen Qwen3-A conditioned on GOLD, SAME as the OPSD(1.7b<-A) capacity cell -> policy axis closes.
#   Usage: ./run_softkl_author_17b.sh <4b|8b|14b>
set -u
cd "$(dirname "$0")"
A="${1:?usage: <4b|8b|14b>}"
case "$A" in 4b) MT=Qwen/Qwen3-4B;; 8b) MT=Qwen/Qwen3-8B;; 14b) MT=Qwen/Qwen3-14B;; *) echo bad; exit 1;; esac
M=Qwen/Qwen3-1.7B
export BARE_STMT=1 PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NCCL_SOCKET_IFNAME=enp71s0 NCCL_P2P_DISABLE=0 NCCL_SHM_DISABLE=0
PY=/home/ubuntu/hantaoyu/.venv/bin/python3; ACC=/home/ubuntu/hantaoyu/.venv/bin/accelerate
TRAIN=data/proverqa_train.json; TEST=data/proverqa_test.json; AB=results/ab_opsd; mkdir -p "$AB" logs; ts(){ date +%H:%M:%S; }
AUTHOR=$AB/ladder_author_${A}_gold.jsonl
LADTRACE=$AB/traj_bare_ladder${A}_gold_17b.jsonl
[ -s "$AUTHOR" ] || { echo "MISSING author gold trace $AUTHOR"; exit 1; }

# ---- Stage 1: ensure the 1.7B ladder re-derivation trace exists (regen via 8-way shard if lost) ----
if [ ! -s "$LADTRACE" ] || [ "$(wc -l <"$LADTRACE" 2>/dev/null)" -lt 1200 ]; then
  echo "[$A] gen 1.7B<-$A ladder trace $(ts)"; pids=()
  for i in $(seq 0 7); do
    CUDA_VISIBLE_DEVICES=$i $PY gen.py --model "$M" --data "$TRAIN" --n 1200 --hint ladder --author-traj "$AUTHOR" \
      --shard $i/8 --max-new 8192 --temperature 0.7 --tp 1 --gpu-mem 0.85 \
      --out ${LADTRACE%.jsonl}.shard$i.jsonl > logs/genlad_${A}_17b.shard$i.log 2>&1 & pids+=($!)
  done; rc=0; for p in "${pids[@]}"; do wait $p||rc=1; done
  [ $rc = 0 ] || { echo "[$A] ladder-gen FAIL"; exit 1; }
  cat ${LADTRACE%.jsonl}.shard*.jsonl > "$LADTRACE"; rm -f ${LADTRACE%.jsonl}.shard*.jsonl
  echo "[$A] ladder trace $(wc -l <$LADTRACE) rows $(ts)"
fi

# ---- Stage 2: train+eval a soft-KL cell (teacher = frozen A + gold) ----
run_cell(){ local TAG="$1" STATIC="$2"
  [ -s "$STATIC" ] || { echo "[$TAG] MISSING $STATIC"; return 1; }
  local OUT=/opt/dlami/nvme/ckpt_ladder/ckpt_${TAG}; rm -rf "$OUT"
  rm -f "$AB"/eval_${TAG}_s*.jsonl results/eval_${TAG}_s*.jsonl 2>/dev/null
  echo "===== [$TAG] soft-KL off-policy-static, teacher=frozen $A+gold, tokens=$STATIC $(ts) ====="
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 $ACC launch --config_file accelerate.yaml --num_processes 8 --main_process_port 13492 \
    opsd_train.py --model "$M" --data "$TRAIN" \
    --off-policy-static --static-traj "$STATIC" --tier 3 --no-gold-filter \
    --teacher-model-path "$MT" \
    --bs 1 --grad-accum 1 --max-completion 8192 --max-prompt 1280 \
    --jsd-clip 1000000000 --beta 0.0 --temperature 1.1 \
    --lora-targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
    --out "$OUT" --save-steps 50 --save-limit 20 --max-steps 400 > logs/${TAG}_train.log 2>&1
  echo "[$TAG] ckpts $(ls -d $OUT/checkpoint-* 2>/dev/null|wc -l) $(ts)"
  local i=0
  for ck in $(ls -d $OUT/checkpoint-* 2>/dev/null|sort -t- -k2 -n); do
    [ -f "$ck/adapter_model.safetensors" ]||continue; local st=$(basename $ck|sed 's/.*-//')
    CUDA_VISIBLE_DEVICES=$((i%8)) $PY eval.py --model "$M" --adapter "$ck" --data "$TEST" --tag ${TAG}_s${st} \
      --tp 1 --temperature 0 --max-new 8192 --gpu-mem 0.9 > logs/eval_${TAG}_s${st}.log 2>&1 & i=$((i+1)); [ $((i%8)) -eq 0 ] && wait
  done; wait
  mv results/eval_${TAG}_s*.jsonl "$AB/" 2>/dev/null
  echo "=== [$TAG] per-step z3 ==="
  for f in $(ls $AB/eval_${TAG}_s*.jsonl 2>/dev/null|sort -t s -k2 -n); do local st=$(echo $f|grep -oE '_s[0-9]+'|grep -oE '[0-9]+')
    $PY -c "import json;r=[json.loads(l) for l in open('$f')];print(f'  s{\"$st\":<4} {100*sum(1 for x in r if x.get(chr(97)+chr(110)+chr(115)+chr(119)+chr(101)+chr(114)+chr(95)+chr(99)+chr(111)+chr(114)+chr(114)+chr(101)+chr(99)+chr(116)))/len(r):.1f}')"; done
  echo "SOFTKL_${TAG}_DONE $(ts)"
}
run_cell softkl_direct_${A}_17b "$AUTHOR"
run_cell softkl_ladder_${A}_17b "$LADTRACE"
echo "SOFTKL_AUTHOR_${A}_BOTH_DONE $(ts)"
