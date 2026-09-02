#!/bin/bash
# ON-POLICY OPSD self-distillation, privilege in {gold,skeleton,vocab,ladder}, ProverQA, ALL-1200.
# Differs from run_selfdistill_priv.sh (soft-SFT) in EXACTLY two ways:
#   (1) NO --off-policy-static  -> the base STUDENT rolls out ON-POLICY (vLLM colocate); the privileged
#       teacher (= SAME model conditioned on the privilege) scores the student's own generated tokens.
#   (2) OPSD hyperparams: on-policy peaks early -> --max-steps 150 --save-steps 25 (paper cadence).
# EVERYTHING ELSE IS IDENTICAL, incl. TRACE STAGING for ALL modes: the privileged student/teacher is
# conditioned on the PRIVILEGE (skeleton/gold/vocab/ladder), NOT always gold. gold/skel/vocab -> tier-3
# with --hint (teacher prompt built from gold FOL + hint transform); ladder -> tier-1 --teacher-traj.
# Usage: ./run_opsd_priv.sh <1.7b|4b|8b|14b|32b> <gold|skeleton|vocab|ladder>
set -u
SZ="${1:?usage: run_opsd_priv.sh <size> <gold|skeleton|vocab|ladder>}"
PRIV="${2:?need privilege}"
cd "$(dirname "$0")"
PY="${PY:-/home/ubuntu/hantaoyu/.venv/bin/python3}"
ACC="${ACC:-/home/ubuntu/hantaoyu/.venv/bin/accelerate}"
ACFG="${ACFG:-accelerate.yaml}"                    # ZeRO-2 (≤14b). 32b overrides to accelerate_zero3.yaml below.
export HF_HOME="${HF_HOME:-/opt/dlami/nvme/hf}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
[ -n "${NCCL_IF:-}" ] && export NCCL_SOCKET_IFNAME="$NCCL_IF" NCCL_P2P_DISABLE=0 NCCL_SHM_DISABLE=0
case "$SZ" in
  1.7b) M="Qwen/Qwen3-1.7B"; AUTH=4b; TP=1;;
  4b)   M="Qwen/Qwen3-4B";   AUTH=8b; TP=1;;
  8b)   M="Qwen/Qwen3-8B";   AUTH=14b; TP=1;;
  14b)  M="Qwen/Qwen3-14B";  AUTH=32b; TP=1;;
  32b)  M="Qwen/Qwen3-32B";  AUTH=none; TP=2; ACFG=accelerate_zero3.yaml;;
  *) echo "bad size $SZ"; exit 1;;
esac
TRAIN=data/proverqa_train.json; TEST=data/proverqa_test.json; CF=data/proverqa_cf_eval.json
mkdir -p logs results

# ---------- PHASE 0: privilege-conditioned self-trace (gen if missing) — SAME as soft-SFT ----------
gen_trace(){ local hint=$1 out=$2
  [ -s "$out" ] && { echo "[gen] $out exists ($(wc -l <$out) rows)"; return; }
  echo "[gen] $SZ $hint self-trace -> $out (privileged model sees ONLY $hint, no gold)"
  CUDA_VISIBLE_DEVICES=0 $PY gen.py --model "$M" --data "$TRAIN" --n 1200 --hint "$hint" \
    --max-new 8192 --temperature 0.7 --tp 1 ${TP_EAGER:-} --out "$out" > logs/gen_${hint}_${SZ}.log 2>&1
}
case "$PRIV" in
  gold)     STATIC=results/traj_priv_${SZ}.jsonl;      HINT_ARG="";                TAG=opsd_gold_${SZ};   TRACE_SZ=$SZ;   TRACE_PRIV=gold;;
  skeleton) STATIC=results/traj_priv_skel_${SZ}.jsonl; HINT_ARG="--hint skeleton"; TAG=opsd_skel_${SZ};   TRACE_SZ=$SZ;   TRACE_PRIV=skeleton;;
  vocab)    STATIC=results/traj_priv_vocab_${SZ}.jsonl; HINT_ARG="--hint vocab";   TAG=opsd_vocab_${SZ};  TRACE_SZ=$SZ;   TRACE_PRIV=vocab;;
  ladder)   [ "$AUTH" = none ] && { echo "no +1 author for $SZ — skip ladder"; exit 0; }
            STATIC=results/traj_priv_${AUTH}.jsonl;    HINT_ARG="";                TAG=opsd_ladder_${SZ}; TRACE_SZ=$AUTH; TRACE_PRIV=gold;;
  *) echo "bad privilege $PRIV"; exit 1;;
esac
# ---- SOURCE OF TRUTH = REGISTRY. Materialize the authoritative trace into results/ (managed scratch). ----
# ALL OPSD modes require the privilege trace (the privileged student/teacher is conditioned on the
# privilege). results/ is NOT sourced-from; it is where the registry trace is STAGED for the trainer.
REG_TRACE_DIR="registry/qwen3_proverqa/trace/trace_qwen3_${TRACE_SZ}_proverqa_${TRACE_PRIV}"
S3_TRACE="s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_proverqa/trace/trace_qwen3_${TRACE_SZ}_proverqa_${TRACE_PRIV}"
if [ ! -s "$STATIC" ]; then
  if [ -s "$REG_TRACE_DIR/$(basename "$STATIC")" ]; then
    cp "$REG_TRACE_DIR/$(basename "$STATIC")" "$STATIC"; echo "[trace] staged from local registry: $REG_TRACE_DIR"
  elif aws s3 ls "$S3_TRACE/$(basename "$STATIC")" --region eu-south-1 >/dev/null 2>&1; then
    aws s3 cp "$S3_TRACE/$(basename "$STATIC")" "$STATIC" --region eu-south-1 --only-show-errors && echo "[trace] pulled from S3 registry: $S3_TRACE"
  elif [ "$PRIV" = skeleton ] || [ "$PRIV" = vocab ]; then
    gen_trace "$PRIV" "$STATIC"
  fi
fi
[ -s "$STATIC" ] || { echo "MISSING trace: no $STATIC, no registry trace at $REG_TRACE_DIR (or S3), and gold/ladder cannot self-gen — generate + ingest the trace first"; exit 1; }
if [ ! -s "$REG_TRACE_DIR/$(basename "$STATIC")" ]; then
  mkdir -p "$REG_TRACE_DIR"; cp "$STATIC" "$REG_TRACE_DIR/"
  aws s3 cp "$STATIC" "$S3_TRACE/$(basename "$STATIC")" --region eu-south-1 --only-show-errors && echo "[trace] mirrored freshly-generated trace back to registry (local+S3)"
fi

# ---------- PHASE 1: ON-POLICY OPSD (student rolls out; teacher conditioned on the privilege) ----------
OUT=checkpoints/${TAG}; rm -rf "$OUT"
rm -f results/eval_${TAG}_s*.jsonl results/eval_cf_${TAG}_s*.jsonl 2>/dev/null    # registry-safety
NPROC=8; GPUS=0,1,2,3,4,5,6,7
# OPSD HYPERPARAMS — DEFAULTS MATCH THE SOFT-SFT SWEEP for apples-to-apples (isolate on- vs off-policy):
#   JSD_CLIP 1e9 = NOCLIP (same as soft-SFT runner; our finding: noclip lets Tier-3 OPSD reach 80-84%).
#   MAX_STEPS 400 / SAVE_STEPS 50 → 8 checkpoints, step-matched to the soft-SFT sweep.
#   (Override for the paper-clip arm: JSD_CLIP=0.05 MAX_STEPS=150 SAVE_STEPS=25 bash run_opsd_priv.sh ...)
JSD_CLIP="${JSD_CLIP:-1000000000}"; MAX_STEPS="${MAX_STEPS:-400}"; SAVE_STEPS="${SAVE_STEPS:-50}"
MAXC="${MAXC:-8192}"        # on-policy student rollout length (vLLM). Lower for tight GPU memory.
if [ "$PRIV" = ladder ]; then
  # ladder tier-1 ON-POLICY: student ROLLS OUT (no --off-policy-static); teacher scores with the +1-author trace
  PRIV_ARGS="--tier 1 --teacher-traj $STATIC --no-gold-filter"
else
  # gold/skeleton/vocab tier-3 ON-POLICY: teacher conditioned on the PRIVILEGE (--hint => skeleton/vocab; gold if none)
  PRIV_ARGS="--tier 3 $HINT_ARG --no-gold-filter"
fi
# vLLM colocate recipe. ≤14b: tp1 colocate @ gpu-mem 0.5 (fits). 32b: the full unsharded engine + ZeRO-3
# OOM at tp1 → SHARD the colocated engine (--vllm-tp 2) + --vllm-sleep (offload engine during optimizer
# step). VLLM_DISABLE_CUSTOM_ALL_REDUCE=1 (set in opsd_train.py) avoids the NVSwitch tp>1 crash IN-PROCESS
# (colocate), so no --enforce_eager needed → keeps CUDA graphs → ~8x faster than the server+eager fallback.
if [ "$SZ" = 32b ]; then VLLM_ARGS="--vllm-mode colocate --gpu-mem 0.45 --vllm-tp 2 --vllm-sleep"
else                     VLLM_ARGS="--vllm-mode colocate --gpu-mem 0.5"; fi
echo "===== [$TAG] ON-POLICY OPSD @${MAX_STEPS} clip=$JSD_CLIP ($M): $PRIV_ARGS | $VLLM_ARGS ====="
CUDA_VISIBLE_DEVICES=$GPUS $ACC launch --config_file "$ACFG" --num_processes $NPROC --main_process_port 13481 \
  opsd_train.py --model "$M" --data "$TRAIN" $PRIV_ARGS \
  --bs 1 --grad-accum 1 --max-completion $MAXC --max-prompt 1280 \
  --jsd-clip $JSD_CLIP --beta 0.0 --temperature 1.1 \
  $VLLM_ARGS \
  --lora-targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
  --out "$OUT" --save-steps $SAVE_STEPS --save-limit 20 --max-steps $MAX_STEPS > logs/train_${TAG}.log 2>&1
echo "[$TAG] ckpts: $(ls -d $OUT/checkpoint-* 2>/dev/null|wc -l)"

# 32b empty-adapter guard (ZeRO-3 trap)
if [ "$SZ" = 32b ]; then
  for ck in $OUT/checkpoint-*; do f="$ck/adapter_model.safetensors"; [ -f "$f" ]||continue
    [ "$(stat -c%s "$f")" -lt 104857600 ] && { echo "[GUARD] EMPTY $f — ABORT"; exit 1; }; done
fi

# ---------- CRASH-SAFETY: push trained adapters to S3 NOW (before the slow eval phase) ----------
CFG_ES="qwen3_${SZ}_proverqa_opsd_${PRIV}"
S3CK="s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_proverqa/checkpoint/${CFG_ES}/checkpoints"
ESTAGE="registry/qwen3_proverqa/checkpoint/${CFG_ES}/checkpoints"; mkdir -p "$ESTAGE"
for ck in $(ls -d $OUT/checkpoint-* 2>/dev/null|sort -t- -k2 -n); do
  st=$(basename "$ck"|sed 's/.*-//'); dd="$ESTAGE/checkpoint-$st"; mkdir -p "$dd"
  for wf in adapter_model.safetensors adapter_config.json; do [ -f "$ck/$wf" ] && cp "$ck/$wf" "$dd/"; done
done
aws s3 sync "$ESTAGE/" "$S3CK/" --region eu-south-1 --only-show-errors && \
  echo "[$TAG] adapters pushed to S3 (pre-eval crash-safety): $(ls -d $ESTAGE/checkpoint-* 2>/dev/null|wc -l)" || \
  echo "[$TAG] !!! adapter pre-eval S3 push FAILED"

# ---------- PHASE 2: eval each ckpt on test + CF (generate only; dual-score offline on coordinator) ----------
MAXW=8192
evalone(){ local G0=$1 ck=$2; [ -f "$ck/adapter_model.safetensors" ]||return; local st=$(basename $ck|sed 's/.*-//')
  if [ "$SZ" = 32b ]; then local GA="$G0,$((G0+1))"; else local GA="$G0"; fi
  CUDA_VISIBLE_DEVICES=$GA $PY eval.py --model "$M" --adapter "$ck" --data "$TEST" --tag ${TAG}_s${st} \
    --tp $TP --temperature 0 --max-new $MAXW --gpu-mem 0.9 > logs/eval_${TAG}_s${st}.log 2>&1
  CUDA_VISIBLE_DEVICES=$GA $PY eval.py --model "$M" --adapter "$ck" --data "$CF" --tag cf_${TAG}_s${st} \
    --tp $TP --temperature 0 --max-new 8192 --gpu-mem 0.9 > logs/eval_cf_${TAG}_s${st}.log 2>&1; }
i=0
for ck in $(ls -d $OUT/checkpoint-* 2>/dev/null|sort -t- -k2 -n); do
  if [ "$SZ" = 32b ]; then evalone $(( (i%4)*2 )) "$ck" & else evalone $((i%8)) "$ck" & fi
  i=$((i+1)); [ "$SZ" = 32b ] && { [ $((i%4)) -eq 0 ] && wait; } || { [ $((i%8)) -eq 0 ] && wait; }
done; wait
echo "[$TAG] DONE — test:$(ls results/eval_${TAG}_s*.jsonl 2>/dev/null|wc -l) cf:$(ls results/eval_cf_${TAG}_s*.jsonl 2>/dev/null|wc -l)"
