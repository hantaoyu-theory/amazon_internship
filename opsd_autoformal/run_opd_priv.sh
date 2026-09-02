#!/bin/bash
# OPD column for the PRIVILEGE-author 4B tables (vocab / base). On-policy: the 4B student rolls out LIVE
# (BARE, NL-only); a frozen xB teacher conditioned on the SAME privilege as the author scores the rollouts
# (forward-KL, tier-3-style but hint-overridden). This is the "model-as-scorer" cell for the vocab/base tables.
#   priv=vocab -> teacher sees the predicate SET (--hint vocab)
#   priv=base  -> teacher sees the BARE NL only, NO gold (--hint opd)   [pure capability scorer]
#   Usage: ./run_opd_priv.sh <student S> <author A> <vocab|base>
#     e.g. ./run_opd_priv.sh 4b 8b vocab
# Registry dest: qwen3_<S>_seeing_<A>_<priv>_opd/soft/seed<N>  (matches the _vocab_/_base_ sub-trees).
set -u
cd "$(dirname "$0")"
S="${1:?usage: <student> <author> <vocab|base>}"; A="${2:?need author}"; PRIV="${3:?need vocab|base}"
SEED="${4:-1}"
mdl(){ case "$1" in 1.7b) echo Qwen/Qwen3-1.7B;; 4b) echo Qwen/Qwen3-4B;; 8b) echo Qwen/Qwen3-8B;;
                    14b) echo Qwen/Qwen3-14B;; 32b) echo Qwen/Qwen3-32B;; *) echo BAD;; esac; }
MS=$(mdl "$S"); MT=$(mdl "$A"); [ "$MS" = BAD ] || [ "$MT" = BAD ] && { echo bad size; exit 1; }
case "$PRIV" in
  vocab) HINT="--hint vocab";;      # teacher sees predicate set
  base)  HINT="--hint opd";;        # teacher sees BARE NL, no gold (capability scorer)
  *) echo "priv must be vocab|base"; exit 1;;
esac
export BARE_STMT=1 PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NCCL_SOCKET_IFNAME=enp71s0 VLLM_DISABLE_CUSTOM_ALL_REDUCE=1 VLLM_ALLREDUCE_USE_SYMM_MEM=0
PY=/home/ubuntu/hantaoyu/.venv/bin/python3; ACC=/home/ubuntu/hantaoyu/.venv/bin/accelerate
TRAIN=data/proverqa_train.json; TEST=data/proverqa_test.json; AB=results/ab_opsd; mkdir -p "$AB" logs; ts(){ date +%H:%M:%S; }
TAG=opd_${PRIV}_${S}stu_teacher${A}; SFX=""; [ "$SEED" != 1 ] && SFX="_seed${SEED}"; TAG=${TAG}${SFX}
# teacher path: cross-model when A!=S (always true here: 4B student, bigger author). 32B author -> device_map.
XARG="--teacher-model-path $MT"
if [ "$A" = 32b ]; then export TEACHER_DEVICE_MAP=auto; ACFG=accelerate_single.yaml; NPROC=1; GMEM=0.25
elif [ "$A" = 14b ]; then ACFG=accelerate.yaml; NPROC=8; GMEM=0.25   # 28GB teacher colocate -> vLLM must be small or OOM
else ACFG=accelerate.yaml; NPROC=8; GMEM=0.5; fi
OUT=/opt/dlami/nvme/ckpt_ladder/ckpt_${TAG}; rm -rf "$OUT"; rm -f "$AB"/eval_${TAG}_s*.jsonl results/eval_${TAG}_s*.jsonl 2>/dev/null

echo "[$TAG] OPD on-policy: student=$S rolls out; teacher=frozen $A + $PRIV ($HINT) scores $(ts)"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 $ACC launch --config_file "$ACFG" --num_processes $NPROC --main_process_port 13497 \
  opsd_train.py --model "$MS" --data "$TRAIN" --no-gold-filter $HINT $XARG \
  --vllm-mode colocate --gpu-mem $GMEM \
  --bs 1 --grad-accum 1 --max-completion 8192 --max-prompt 1280 \
  --jsd-clip 1000000000 --beta 0.0 --temperature 1.1 --seed $SEED \
  --lora-targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
  --out "$OUT" --save-steps 50 --save-limit 20 --max-steps 400 > logs/${TAG}_train.log 2>&1
echo "[$TAG] ckpts $(ls -d $OUT/checkpoint-* 2>/dev/null|wc -l) $(ts)"
i=0
for ck in $(ls -d $OUT/checkpoint-* 2>/dev/null|sort -t- -k2 -n); do
  [ -f "$ck/adapter_model.safetensors" ]||continue; st=$(basename $ck|sed 's/.*-//')
  CUDA_VISIBLE_DEVICES=$((i%8)) $PY eval.py --model "$MS" --adapter "$ck" --data "$TEST" --tag ${TAG}_s${st} \
    --tp 1 --temperature 0 --max-new 8192 --gpu-mem 0.9 > logs/eval_${TAG}_s${st}.log 2>&1 & i=$((i+1)); [ $((i%8)) -eq 0 ] && wait
done; wait
mv results/eval_${TAG}_s*.jsonl "$AB/" 2>/dev/null
echo "=== [$TAG] per-step z3 ==="
for f in $(ls $AB/eval_${TAG}_s*.jsonl 2>/dev/null|sort -t s -k2 -n); do st=$(echo $f|grep -oE '_s[0-9]+'|grep -oE '[0-9]+')
  $PY -c "import json;r=[json.loads(l) for l in open('$f')];print(f'  s{\"$st\":<4} {100*sum(1 for x in r if x.get(chr(97)+chr(110)+chr(115)+chr(119)+chr(101)+chr(114)+chr(95)+chr(99)+chr(111)+chr(114)+chr(114)+chr(101)+chr(99)+chr(116)))/len(r):.1f}')"; done
echo "OPD_${PRIV}_${S}stu_${A}_DONE $(ts)"
