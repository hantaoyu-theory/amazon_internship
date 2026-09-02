#!/bin/bash
# SOFT-KL SFT (off-policy), GENERAL <student> <author>. Produces BOTH objective-axis cells for one
# (student, author) pair — the soft-KL siblings of the hard-CE directsft & ladder capacity cells:
#   softkl_direct_<A>_<S>  <- author-A gold tokens          (hard sib = directsft column)
#   softkl_ladder_<A>_<S>  <- <S> re-derivation seeing A     (hard sib = ladder    column)
# TEACHER = frozen Qwen3-<A> conditioned on GOLD (tier-3), the SAME teacher as OPSD(S<-A) -> policy axis closes.
# The ONLY thing that differs between the two cells is the trace TOKEN SOURCE. Everything else
# (teacher, gold FOL, KL formula beta=0 forward-KL, lr 5e-6, temp 1.1, 400 steps) is IDENTICAL.
#
#   Usage: ./run_softkl_cell.sh <student S> <author A> [seed]
#     e.g. ./run_softkl_cell.sh 1.7b 8b     # 1.7B student, 8B author (inst1's table, seed 0)
#          ./run_softkl_cell.sh 1.7b 8b 1   # SAME cell, SEED 1 (independent replicate — inst2)
#          ./run_softkl_cell.sh 1.7b 1.7b   # self cell (teacher = frozen 1.7B+gold, LoRA-off)
#
# SEED (optional 3rd arg, default 0): a DIFFERENT seed reseeds BOTH stochastic stages —
#   (1) ladder-trace generation (temp 0.7 sampling -> gen.py --seed) so the re-derivation TOKENS differ, and
#   (2) training (dataloader shuffle -> opsd_train.py --seed). Eval is greedy (temp 0), seed-independent.
#   Seeded runs write seed-tagged traces/ckpts/tags (…_seedN) so replicates never overwrite seed-0 artifacts.
#   The DIRECT token source (author gold trace) is a FIXED artifact and is NOT reseeded (it is the author
#   model's own trace); its only seed sensitivity is the training shuffle. This is correct + intended.
#
# 32B AUTHOR: needs TEACHER_DEVICE_MAP=auto + single process (64GB teacher can't sit per-rank).
#             This script auto-switches to that path when A=32b. Slower (~tens of s/step) but works.
set -u
cd "$(dirname "$0")"
S="${1:?usage: <student> <author> [seed]}"; A="${2:?usage: <student> <author> [seed]}"; SEED="${3:-0}"
mdl(){ case "$1" in 1.7b) echo Qwen/Qwen3-1.7B;; 4b) echo Qwen/Qwen3-4B;; 8b) echo Qwen/Qwen3-8B;;
                    14b) echo Qwen/Qwen3-14B;; 32b) echo Qwen/Qwen3-32B;; *) echo BAD;; esac; }
MS=$(mdl "$S"); MT=$(mdl "$A")
[ "$MS" = BAD ] || [ "$MT" = BAD ] && { echo "bad size (use 1.7b|4b|8b|14b|32b)"; exit 1; }

export BARE_STMT=1 PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NCCL_SOCKET_IFNAME=enp71s0 NCCL_P2P_DISABLE=0 NCCL_SHM_DISABLE=0
export VLLM_DISABLE_CUSTOM_ALL_REDUCE=1 VLLM_ALLREDUCE_USE_SYMM_MEM=0
PY=/home/ubuntu/hantaoyu/.venv/bin/python3; ACC=/home/ubuntu/hantaoyu/.venv/bin/accelerate
TRAIN=data/proverqa_train.json; TEST=data/proverqa_test.json; AB=results/ab_opsd; mkdir -p "$AB" logs; ts(){ date +%H:%M:%S; }

AUTHOR=$AB/ladder_author_${A}_gold.jsonl                 # direct token source (shared, FIXED artifact — not reseeded)
# seed suffix: seed 0 keeps the canonical (unsuffixed) names so it matches inst1's existing artifacts;
# seed>0 gets a _seedN suffix on traces, ckpts, and tags so replicates are isolated.
SFX=""; [ "$SEED" != 0 ] && SFX="_seed${SEED}"
LADTRACE=$AB/traj_bare_ladder${A}_gold_${S}${SFX}.jsonl  # ladder token source (student- and seed-specific)
[ -s "$AUTHOR" ] || { echo "MISSING author gold trace $AUTHOR — generate it first (see runbook)"; exit 1; }

# self cell (A==S): teacher = same model, LoRA disabled (NO --teacher-model-path). Cross (A!=S): frozen A.
XARG=""; [ "$A" != "$S" ] && XARG="--teacher-model-path $MT"
# 32B author teacher can't fit per-rank -> device_map single-proc path.
if [ "$A" = 32b ] && [ "$A" != "$S" ]; then
  export TEACHER_DEVICE_MAP=auto; ACFG=accelerate_single.yaml; NPROC=1
else
  ACFG=accelerate.yaml; NPROC=8
fi

# ---- Stage 1: ensure the <S>-ladder re-derivation trace exists (regen 8-way if lost). Self-ladder for A==S. ----
if [ "$A" = "$S" ]; then
  LADTRACE=$AB/traj_bare_selfladder_${S}${SFX}.jsonl     # self-ladder = S re-derives seeing its OWN gold
fi
if [ ! -s "$LADTRACE" ] || [ "$(wc -l <"$LADTRACE" 2>/dev/null)" -lt 1200 ]; then
  echo "[$S<-$A seed$SEED] gen ladder trace ($S re-derives seeing $A) -> $LADTRACE $(ts)"; pids=()
  REF=$AUTHOR   # for self, the author gold trace IS S's own gold trace
  for i in $(seq 0 7); do
    # per-shard seed = SEED*8 + i so different SEED => different sampling AND shards stay distinct
    CUDA_VISIBLE_DEVICES=$i $PY gen.py --model "$MS" --data "$TRAIN" --n 1200 --hint ladder --author-traj "$REF" \
      --shard $i/8 --seed $((SEED*8+i)) --max-new 8192 --temperature 0.7 --tp 1 --gpu-mem 0.85 \
      --out ${LADTRACE%.jsonl}.shard$i.jsonl > logs/genlad_${A}_${S}${SFX}.shard$i.log 2>&1 & pids+=($!)
  done; rc=0; for p in "${pids[@]}"; do wait $p||rc=1; done
  [ $rc = 0 ] || { echo "[$S<-$A] ladder-gen FAIL — check logs/genlad_${A}_${S}${SFX}.shard*.log"; exit 1; }
  cat ${LADTRACE%.jsonl}.shard*.jsonl > "$LADTRACE"; rm -f ${LADTRACE%.jsonl}.shard*.jsonl
  echo "[$S<-$A seed$SEED] ladder trace $(wc -l <$LADTRACE) rows $(ts)"
fi

# ---- Stage 2: train+eval one soft-KL cell (teacher = frozen A + gold) ----
run_cell(){ local TAG="$1" STATIC="$2"
  [ -s "$STATIC" ] || { echo "[$TAG] MISSING $STATIC"; return 1; }
  local OUT=/opt/dlami/nvme/ckpt_ladder/ckpt_${TAG}; rm -rf "$OUT"
  rm -f "$AB"/eval_${TAG}_s*.jsonl results/eval_${TAG}_s*.jsonl 2>/dev/null
  echo "===== [$TAG] soft-KL off-policy-static | student=$S teacher=frozen $A+gold | tokens=$STATIC $(ts) ====="
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 $ACC launch --config_file "$ACFG" --num_processes $NPROC --main_process_port 13492 \
    opsd_train.py --model "$MS" --data "$TRAIN" \
    --off-policy-static --static-traj "$STATIC" --tier 3 --no-gold-filter $XARG \
    --bs 1 --grad-accum 1 --max-completion 8192 --max-prompt 1280 \
    --jsd-clip 1000000000 --beta 0.0 --temperature 1.1 --seed $SEED \
    --lora-targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
    --out "$OUT" --save-steps 50 --save-limit 20 --max-steps 400 > logs/${TAG}_train.log 2>&1
  echo "[$TAG] ckpts $(ls -d $OUT/checkpoint-* 2>/dev/null|wc -l) $(ts)"
  local i=0
  for ck in $(ls -d $OUT/checkpoint-* 2>/dev/null|sort -t- -k2 -n); do
    [ -f "$ck/adapter_model.safetensors" ]||continue; local st=$(basename $ck|sed 's/.*-//')
    CUDA_VISIBLE_DEVICES=$((i%8)) $PY eval.py --model "$MS" --adapter "$ck" --data "$TEST" --tag ${TAG}_s${st} \
      --tp 1 --temperature 0 --max-new 8192 --gpu-mem 0.9 > logs/eval_${TAG}_s${st}.log 2>&1 & i=$((i+1)); [ $((i%8)) -eq 0 ] && wait
  done; wait
  mv results/eval_${TAG}_s*.jsonl "$AB/" 2>/dev/null
  echo "=== [$TAG] per-step z3 acc ==="
  for f in $(ls $AB/eval_${TAG}_s*.jsonl 2>/dev/null|sort -t s -k2 -n); do local st=$(echo $f|grep -oE '_s[0-9]+'|grep -oE '[0-9]+')
    $PY -c "import json;r=[json.loads(l) for l in open('$f')];print(f'  s{\"$st\":<4} {100*sum(1 for x in r if x.get(chr(97)+chr(110)+chr(115)+chr(119)+chr(101)+chr(114)+chr(95)+chr(99)+chr(111)+chr(114)+chr(114)+chr(101)+chr(99)+chr(116)))/len(r):.1f}')"; done
  echo "SOFTKL_${TAG}_DONE $(ts)"
}
run_cell softkl_direct_${A}_${S}${SFX} "$AUTHOR"
run_cell softkl_ladder_${A}_${S}${SFX} "$LADTRACE"
echo "SOFTKL_${S}stu_author${A}${SFX}_BOTH_DONE $(ts)"
