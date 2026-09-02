#!/bin/bash
# SOFT-KL SFT, BASE-AUTHOR variant: rows = "xB (NO gold reasoning)" instead of "xB with gold".
# The author is the frozen xB BASE model (capability ladder), NOT gold-privileged. This tests whether the
# ladder benefit is about capability transfer (works with a fallible, ~40-74%-correct reference) rather than
# gold-transfer. Produces the objective-axis siblings for the "xB base" 4B-table:
#   softkl_direct_<A>base_<S>  <- author-A BASE trace tokens          (registry column: sft)
#   softkl_ladder_<A>base_<S>  <- <S> re-derivation seeing A's BASE trace (registry column: ladder)
# TEACHER = frozen xB BASE, conditioned on the BARE NL prompt only (--hint opd => NO gold in teacher context).
# So both the token source AND the teacher are gold-free — a clean capability ladder.
#   Usage: ./run_softkl_cell_base.sh <student S> <author A> [seed]
#     e.g. ./run_softkl_cell_base.sh 4b 8b 1      # 4B student, 8B BASE author, seed1
# SEED convention: sequential upload order, 1-indexed (inst2 -> --seed 1 -> registry seed1).
set -u
cd "$(dirname "$0")"
S="${1:?usage: <student> <author> [seed]}"; A="${2:?usage: <student> <author> [seed]}"; SEED="${3:-1}"
mdl(){ case "$1" in 1.7b) echo Qwen/Qwen3-1.7B;; 4b) echo Qwen/Qwen3-4B;; 8b) echo Qwen/Qwen3-8B;;
                    14b) echo Qwen/Qwen3-14B;; 32b) echo Qwen/Qwen3-32B;; *) echo BAD;; esac; }
MS=$(mdl "$S"); MT=$(mdl "$A")
[ "$MS" = BAD ] || [ "$MT" = BAD ] && { echo "bad size"; exit 1; }
export BARE_STMT=1 PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NCCL_SOCKET_IFNAME=enp71s0 NCCL_P2P_DISABLE=0 NCCL_SHM_DISABLE=0
export VLLM_DISABLE_CUSTOM_ALL_REDUCE=1 VLLM_ALLREDUCE_USE_SYMM_MEM=0
PY=/home/ubuntu/hantaoyu/.venv/bin/python3; ACC=/home/ubuntu/hantaoyu/.venv/bin/accelerate
TRAIN=data/proverqa_train.json; TEST=data/proverqa_test.json; AB=results/ab_opsd; mkdir -p "$AB" logs; ts(){ date +%H:%M:%S; }
SFX=""; [ "$SEED" != 1 ] && SFX="_seed${SEED}"

AUTHOR=$AB/traj_base_${A}.jsonl                          # direct token source = author-A BASE trace (no gold)
LADTRACE=$AB/traj_bare_ladder${A}base_${S}${SFX}.jsonl   # ladder = S re-derives seeing A's BASE trace

# ---- Stage 0: gen author-A BASE trace if missing (8-way shard, bare NL, temp 0.7) ----
if [ ! -s "$AUTHOR" ] || [ "$(wc -l <"$AUTHOR" 2>/dev/null)" -lt 1200 ]; then
  echo "[base $A] gen author BASE trace (frozen $A, bare NL, no privilege) $(ts)"; pids=()
  for i in $(seq 0 7); do
    # NO --privileged, NO --hint => gen.py uses user_base (bare NL). tp for the big authors:
    TPFLAG=""; [ "$A" = 32b ] && TPFLAG="--tp 2"
    CUDA_VISIBLE_DEVICES=$i $PY gen.py --model "$MT" --data "$TRAIN" --n 1200 \
      --shard $i/8 --max-new 8192 --temperature 0.7 --tp 1 --gpu-mem 0.85 \
      --out ${AUTHOR%.jsonl}.shard$i.jsonl > logs/genbase_${A}.shard$i.log 2>&1 & pids+=($!)
  done; rc=0; for p in "${pids[@]}"; do wait $p||rc=1; done
  [ $rc = 0 ] || { echo "[base $A] author-gen FAIL"; exit 1; }
  cat ${AUTHOR%.jsonl}.shard*.jsonl > "$AUTHOR"; rm -f ${AUTHOR%.jsonl}.shard*.jsonl
  echo "[base $A] author trace $(wc -l <$AUTHOR) rows, acc $($PY -c "import json;r=[json.loads(l) for l in open('$AUTHOR')];print(f'{100*sum(1 for x in r if str(x.get(chr(97)+chr(110)+chr(115)+chr(119)+chr(101)+chr(114)+chr(95)+chr(99)+chr(111)+chr(114)+chr(114)+chr(101)+chr(99)+chr(116)))==\"True\")/len(r):.1f}%')") $(ts)"
fi

# ---- Stage 1: gen the <S>-ladder trace (S re-derives seeing A's BASE trace as reference) if missing ----
if [ ! -s "$LADTRACE" ] || [ "$(wc -l <"$LADTRACE" 2>/dev/null)" -lt 1200 ]; then
  echo "[base $S<-$A seed$SEED] gen ladder trace ($S re-derives seeing $A base ref) $(ts)"; pids=()
  for i in $(seq 0 7); do
    CUDA_VISIBLE_DEVICES=$i $PY gen.py --model "$MS" --data "$TRAIN" --n 1200 --hint ladder --author-traj "$AUTHOR" \
      --shard $i/8 --seed $((SEED*8+i)) --max-new 8192 --temperature 0.7 --tp 1 --gpu-mem 0.85 \
      --out ${LADTRACE%.jsonl}.shard$i.jsonl > logs/genladbase_${A}_${S}${SFX}.shard$i.log 2>&1 & pids+=($!)
  done; rc=0; for p in "${pids[@]}"; do wait $p||rc=1; done
  [ $rc = 0 ] || { echo "[base $S<-$A] ladder-gen FAIL"; exit 1; }
  cat ${LADTRACE%.jsonl}.shard*.jsonl > "$LADTRACE"; rm -f ${LADTRACE%.jsonl}.shard*.jsonl
  echo "[base $S<-$A seed$SEED] ladder trace $(wc -l <$LADTRACE) rows $(ts)"
fi

# ---- Stage 2: train+eval one soft-KL cell. Teacher = frozen A BASE, --hint opd (bare NL teacher, NO gold) ----
XARG=""; [ "$A" != "$S" ] && XARG="--teacher-model-path $MT"
if [ "$A" = 32b ] && [ "$A" != "$S" ]; then export TEACHER_DEVICE_MAP=auto; ACFG=accelerate_single.yaml; NPROC=1
else ACFG=accelerate.yaml; NPROC=8; fi
run_cell(){ local TAG="$1" STATIC="$2"
  [ -s "$STATIC" ] || { echo "[$TAG] MISSING $STATIC"; return 1; }
  local OUT=/opt/dlami/nvme/ckpt_ladder/ckpt_${TAG}; rm -rf "$OUT"
  rm -f "$AB"/eval_${TAG}_s*.jsonl results/eval_${TAG}_s*.jsonl 2>/dev/null
  echo "===== [$TAG] soft-KL BASE | student=$S teacher=frozen $A BASE (--hint opd, no gold) | tokens=$STATIC $(ts) ====="
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 $ACC launch --config_file "$ACFG" --num_processes $NPROC --main_process_port 13493 \
    opsd_train.py --model "$MS" --data "$TRAIN" \
    --off-policy-static --static-traj "$STATIC" --hint opd --no-gold-filter $XARG \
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
  echo "=== [$TAG] per-step z3 ==="
  for f in $(ls $AB/eval_${TAG}_s*.jsonl 2>/dev/null|sort -t s -k2 -n); do local st=$(echo $f|grep -oE '_s[0-9]+'|grep -oE '[0-9]+')
    $PY -c "import json;r=[json.loads(l) for l in open('$f')];print(f'  s{\"$st\":<4} {100*sum(1 for x in r if x.get(chr(97)+chr(110)+chr(115)+chr(119)+chr(101)+chr(114)+chr(95)+chr(99)+chr(111)+chr(114)+chr(114)+chr(101)+chr(99)+chr(116)))/len(r):.1f}')"; done
  echo "SOFTKL_${TAG}_DONE $(ts)"
}
run_cell softkl_direct_${A}base_${S}${SFX} "$AUTHOR"
run_cell softkl_ladder_${A}base_${S}${SFX} "$LADTRACE"
echo "SOFTKL_BASE_${S}stu_author${A}${SFX}_BOTH_DONE $(ts)"
