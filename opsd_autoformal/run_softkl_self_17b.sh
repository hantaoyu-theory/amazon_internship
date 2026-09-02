#!/bin/bash
# SOFT-KL SFT (off-policy), 1.7B SELF cell — the objective-axis siblings of the hard-CE baselines:
#   hardsft_golddirect_17b  = 65.7  (hard-CE on 1.7B gold-PRIVILEGED trace)  -> soft-KL sibling here
#   hardsft_selfladder_17b  = 69.7  (hard-CE on 1.7B self-LADDER re-derivation) -> soft-KL sibling here
# Both distill the SAME frozen teacher as the OPSD self cell (63.7): 1.7B base, LoRA disabled,
# conditioned on GOLD FOL (tier-3), beta=0 forward-KL. The ONLY thing that changes vs the hard-CE
# runs is the OBJECTIVE (soft-KL instead of CE) — same target tokens, same teacher, same recipe.
# So soft-vs-hard isolates OBJECTIVE; soft-vs-OPSD(63.7) isolates POLICY (off- vs on-policy).
#   Usage: ./run_softkl_self_17b.sh            (runs both cells sequentially)
set -u
cd "$(dirname "$0")"
export BARE_STMT=1 PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NCCL_SOCKET_IFNAME=enp71s0 NCCL_P2P_DISABLE=0 NCCL_SHM_DISABLE=0
PY=/home/ubuntu/hantaoyu/.venv/bin/python3; ACC=/home/ubuntu/hantaoyu/.venv/bin/accelerate
M=Qwen/Qwen3-1.7B; TRAIN=data/proverqa_train.json; TEST=data/proverqa_test.json
AB=results/ab_opsd; mkdir -p "$AB" logs; ts(){ date +%H:%M:%S; }

# cell TAG  <-  static trace tokens (must be the EXACT BARE trace the hard-CE sibling used)
#  softkl_golddirect_17b <- traj_bare_gold8192_17b.jsonl   (gold-privileged output, acc 88.2; hard sib=65.7)
#  softkl_selfladder_17b <- traj_bare_selfladder_17b.jsonl (self re-derivation,     acc 85.5; hard sib=69.7)
run_cell(){ local TAG="$1" STATIC="$2"
  [ -s "$STATIC" ] || { echo "[$TAG] MISSING static trace $STATIC"; return 1; }
  local OUT=/opt/dlami/nvme/ckpt_ladder/ckpt_${TAG}; rm -rf "$OUT"
  rm -f "$AB"/eval_${TAG}_s*.jsonl results/eval_${TAG}_s*.jsonl 2>/dev/null
  echo "===== [$TAG] soft-KL off-policy-static on $STATIC (frozen 1.7B+gold teacher) $(ts) ====="
  # off-policy-static soft-KL: teacher-force the student on the static trace; teacher = LoRA-disabled base
  # (fixed_teacher=True, hardcoded in opsd_train.py) conditioned on GOLD via tier-3. NO vLLM (static path).
  # Recipe matched to OPSD self cell: bs1 ga1, beta0, temp1.1, noclip, r64/a128, all 1200 (--no-gold-filter).
  # Steps: OPSD used 400/save50; keep the SAME grid so peak-selection is comparable across objective.
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 $ACC launch --config_file accelerate.yaml --num_processes 8 --main_process_port 13488 \
    opsd_train.py --model "$M" --data "$TRAIN" \
    --off-policy-static --static-traj "$STATIC" --tier 3 --no-gold-filter \
    --bs 1 --grad-accum 1 --max-completion 8192 --max-prompt 1280 \
    --jsd-clip 1000000000 --beta 0.0 --temperature 1.1 \
    --lora-targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
    --out "$OUT" --save-steps 50 --save-limit 20 --max-steps 400 > logs/${TAG}_train.log 2>&1
  echo "[$TAG] ckpts $(ls -d $OUT/checkpoint-* 2>/dev/null|wc -l) $(ts)"
  # eval each ckpt (student-only, 8-way, temp0 greedy peak — same as every other capacity cell)
  local i=0
  for ck in $(ls -d $OUT/checkpoint-* 2>/dev/null|sort -t- -k2 -n); do
    [ -f "$ck/adapter_model.safetensors" ]||continue; local st=$(basename $ck|sed 's/.*-//')
    CUDA_VISIBLE_DEVICES=$((i%8)) $PY eval.py --model "$M" --adapter "$ck" --data "$TEST" --tag ${TAG}_s${st} \
      --tp 1 --temperature 0 --max-new 8192 --gpu-mem 0.9 > logs/eval_${TAG}_s${st}.log 2>&1 & i=$((i+1)); [ $((i%8)) -eq 0 ] && wait
  done; wait
  mv results/eval_${TAG}_s*.jsonl "$AB/" 2>/dev/null
  echo "=== [$TAG] per-step z3 acc ==="
  for f in $(ls $AB/eval_${TAG}_s*.jsonl 2>/dev/null|sort -t s -k2 -n); do local st=$(echo $f|grep -oE '_s[0-9]+'|grep -oE '[0-9]+')
    $PY -c "import json;r=[json.loads(l) for l in open('$f')];print(f'  s{\"$st\":<4} {100*sum(1 for x in r if x.get(chr(97)+chr(110)+chr(115)+chr(119)+chr(101)+chr(114)+chr(95)+chr(99)+chr(111)+chr(114)+chr(114)+chr(101)+chr(99)+chr(116)))/len(r):.1f}')"; done
  echo "SOFTKL_${TAG}_DONE $(ts)"
}

run_cell softkl_golddirect_17b "$AB/traj_bare_gold8192_17b.jsonl"
run_cell softkl_selfladder_17b "$AB/traj_bare_selfladder_17b.jsonl"
echo "SOFTKL_SELF_17B_BOTH_DONE $(ts)"
