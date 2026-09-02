#!/bin/bash
# SELF-DISTILLATION soft-KL, privilege in {gold,skeleton,vocab,ladder}, ProverQA, ALL-1200 (no gold filter).
# Pipeline per cell: (0) GEN privilege-conditioned self-traces if needed → (1) soft-SFT base student on them
# (teacher = SAME model conditioned on the SAME privilege; NO gold in skeleton/vocab) → (2) eval each ckpt
# on test + CF (scored offline later with BOTH vampire + fixed-z3).
# SELF-DISTILLATION: teacher & student are the SAME size. Privilege is the ONLY thing the teacher sees.
# Usage: ./run_selfdistill_priv.sh <1.7b|4b|8b|14b|32b> <gold|skeleton|vocab|ladder>
set -u
SZ="${1:?usage: run_selfdistill_priv.sh <size> <gold|skeleton|vocab|ladder>}"
PRIV="${2:?need privilege}"
cd "$(dirname "$0")"
PY="${PY:-/home/ubuntu/hantaoyu/.venv/bin/python3}"
ACC="${ACC:-/home/ubuntu/hantaoyu/.venv/bin/accelerate}"
ACFG="${ACFG:-accelerate.yaml}"                    # ZeRO-2 ga=1 (≤14b). 32b overrides to accelerate_zero3.yaml below.
export HF_HOME="${HF_HOME:-/opt/dlami/nvme/hf}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export BARE_STMT=1                                 # <<< BARE prompt (orig SYSTEM guardrail + bare-statement q) — registry rebuild
export PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH  # <<< vLLM 0.11 torch.compile needs `ninja` on PATH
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

# ---------- PHASE 0: privilege-conditioned self-trace (gen if missing) ----------
gen_trace(){ local hint=$1 out=$2
  [ -s "$out" ] && { echo "[gen] $out exists ($(wc -l <$out) rows)"; return; }
  echo "[gen] $SZ $hint self-trace -> $out (privileged model sees ONLY $hint, no gold)"
  CUDA_VISIBLE_DEVICES=0 $PY gen.py --model "$M" --data "$TRAIN" --n 1200 --hint "$hint" \
    --max-new 8192 --temperature 0.7 --tp 1 ${TP_EAGER:-} --out "$out" > logs/gen_${hint}_${SZ}.log 2>&1
}
case "$PRIV" in
  gold)     STATIC=results/traj_priv_${SZ}.jsonl;      HINT_ARG="";                TAG=sd_gold_${SZ};   TRACE_SZ=$SZ;   TRACE_PRIV=gold;;
  skeleton) STATIC=results/traj_priv_skel_${SZ}.jsonl; HINT_ARG="--hint skeleton"; TAG=sd_skel_${SZ};   TRACE_SZ=$SZ;   TRACE_PRIV=skeleton;;
  vocab)    STATIC=results/traj_priv_vocab_${SZ}.jsonl; HINT_ARG="--hint vocab";   TAG=sd_vocab_${SZ};  TRACE_SZ=$SZ;   TRACE_PRIV=vocab;;
  ladder)   [ "$AUTH" = none ] && { echo "no +1 author for $SZ — skip ladder"; exit 0; }
            STATIC=results/traj_priv_${AUTH}.jsonl;    HINT_ARG="";                TAG=sd_ladder_${SZ}; TRACE_SZ=$AUTH; TRACE_PRIV=gold;;
  *) echo "bad privilege $PRIV"; exit 1;;
esac
# ---- SOURCE OF TRUTH = REGISTRY. Materialize the authoritative trace into results/ (managed scratch). ----
# results/ is NOT sourced-from; it is where the registry trace is STAGED so the trainer can read it.
REG_TRACE_DIR="registry/qwen3_proverqa/trace/trace_qwen3_${TRACE_SZ}_proverqa_${TRACE_PRIV}"
S3_TRACE="s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_proverqa/trace/trace_qwen3_${TRACE_SZ}_proverqa_${TRACE_PRIV}"
if [ ! -s "$STATIC" ]; then
  # 1) local registry  2) S3 registry  3) (skeleton/vocab only) regenerate
  if [ -s "$REG_TRACE_DIR/$(basename "$STATIC")" ]; then
    cp "$REG_TRACE_DIR/$(basename "$STATIC")" "$STATIC"; echo "[trace] staged from local registry: $REG_TRACE_DIR"
  elif aws s3 ls "$S3_TRACE/$(basename "$STATIC")" --region eu-south-1 >/dev/null 2>&1; then
    aws s3 cp "$S3_TRACE/$(basename "$STATIC")" "$STATIC" --region eu-south-1 --only-show-errors && echo "[trace] pulled from S3 registry: $S3_TRACE"
  elif [ "$PRIV" = skeleton ] || [ "$PRIV" = vocab ]; then
    gen_trace "$PRIV" "$STATIC"   # no registry trace yet — generate, then it will be ingested to the registry below
  fi
fi
[ -s "$STATIC" ] || { echo "MISSING trace: no $STATIC, no registry trace at $REG_TRACE_DIR (or S3), and gold/ladder cannot self-gen — generate + ingest the trace first"; exit 1; }
# keep the registry copy authoritative: if we just generated it, mirror back into the registry trace folder
if [ ! -s "$REG_TRACE_DIR/$(basename "$STATIC")" ]; then
  mkdir -p "$REG_TRACE_DIR"; cp "$STATIC" "$REG_TRACE_DIR/"
  aws s3 cp "$STATIC" "$S3_TRACE/$(basename "$STATIC")" --region eu-south-1 --only-show-errors && echo "[trace] mirrored freshly-generated trace back to registry (local+S3)"
fi

# ---------- PHASE 1: soft-SFT (teacher = same model + same privilege; all 1200) ----------
OUT=checkpoints/${TAG}; rm -rf "$OUT"
# CLEAN stale eval outputs for THIS tag so a rerun / ingest never mixes old+new step files (registry-safety)
rm -f results/eval_${TAG}_s*.jsonl results/eval_cf_${TAG}_s*.jsonl 2>/dev/null
NPROC=8; GPUS=0,1,2,3,4,5,6,7
if [ "$PRIV" = ladder ]; then
  # ladder: tier-1, teacher conditions on the +1-author reasoning trace; student teacher-forces on it
  PRIV_ARGS="--tier 1 --teacher-traj $STATIC --off-policy-static --no-gold-filter"
else
  # gold/skeleton/vocab: tier-3 off-policy-static on the privilege-conditioned self-trace; teacher sees the privilege
  PRIV_ARGS="--off-policy-static --static-traj $STATIC --tier 3 $HINT_ARG --no-gold-filter"
fi
echo "===== [$TAG] self-distill soft-KL @300 ($M): $PRIV_ARGS ====="
CUDA_VISIBLE_DEVICES=$GPUS $ACC launch --config_file "$ACFG" --num_processes $NPROC --main_process_port 13480 \
  opsd_train.py --model "$M" --data "$TRAIN" $PRIV_ARGS \
  --bs 1 --grad-accum 1 --max-completion 8192 --max-prompt 1280 \
  --jsd-clip 1000000000 --beta 0.0 --temperature 1.1 \
  --lora-targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
  --out "$OUT" --save-steps 50 --save-limit 20 --max-steps 400 > logs/train_${TAG}.log 2>&1
echo "[$TAG] ckpts: $(ls -d $OUT/checkpoint-* 2>/dev/null|wc -l)"

# 32b empty-adapter guard (ZeRO-3 trap)
if [ "$SZ" = 32b ]; then
  for ck in $OUT/checkpoint-*; do f="$ck/adapter_model.safetensors"; [ -f "$f" ]||continue
    [ "$(stat -c%s "$f")" -lt 104857600 ] && { echo "[GUARD] EMPTY $f — ABORT"; exit 1; }; done
fi

# ---------- CRASH-SAFETY: push trained adapters to S3 NOW (before the slow eval phase) ----------
# adapters are expensive; eval outputs are cheap+regenerable. Get adapters durable immediately.
CFG_ES="qwen3_${SZ}_proverqa_softsft_${PRIV}"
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
EE=""; MAXW=8192   # UNIFIED gen/eval budget (was 36864); all generation+eval at 8192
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
