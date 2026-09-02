#!/bin/bash
# ============================================================================================
# GOLD + VOCAB (+XOR) REINFORCEMENT — two on-policy OPD (OPSD) cells.
#
#   exp1: student 1.7B, teacher 1.7B (self), privilege = gold + vocab + "translate XOR into ⊕"
#   exp2: student 1.7B, teacher 4B,          privilege = gold + vocab
#
# These REPLICATE the existing gold-OPD 1.7b / 4b cells EXACTLY (same BARE prompt family, same
# budget, clipping OFF, forward-KL beta=0, 400 steps, all-1200 --no-gold-filter, LoRA all-linear),
# changing ONLY the teacher privilege content (add the alphabetized predicate SET below the gold
# FOL block; exp1 also adds the verbatim XOR directive). Method=opd = ON-POLICY, so SRC="" and
# there is NO stage-0 teacher trace / stage-1 DPS re-derivation — the privilege-conditioned frozen
# teacher scores the student's live rollout with per-token forward KL.
#
# Prompts were shown to the user before launch (via /tmp/show_prompts.py, built from the SAME
# collator builders _teacher_text_gold_vocab_xor / _teacher_text_gold_vocab this run uses).
# ============================================================================================
set -u
cd "$(dirname "$0")"

# ---------------- environment (BARE prompt mandatory: BARE_STMT=1) — identical to run_iclr_table.sh ---
export BARE_STMT=1 PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NCCL_SOCKET_IFNAME=enp71s0 NCCL_P2P_DISABLE=0 NCCL_SHM_DISABLE=0
export VLLM_DISABLE_CUSTOM_ALL_REDUCE=1 VLLM_ALLREDUCE_USE_SYMM_MEM=0
PY=/home/ubuntu/hantaoyu/.venv/bin/python3; ACC=/home/ubuntu/hantaoyu/.venv/bin/accelerate

# ---------------- fixed protocol constants (must match run_iclr_table.sh) ----------------
STU=1.7b; MS=Qwen/Qwen3-1.7B
MAXTOK=8192; TEMP=0.7; NS=8; STEPS=400; SAVE=50
TRAIN=data/proverqa_train.json
TEST=data/proverqa_test.json
PW=data/proofwriter_gold_test.json
FOLIO=data/folio_test.json
AB=results/iclr; CKROOT=/opt/dlami/nvme/ckpt_iclr
REGION=eu-south-1
REG=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_proverqa_newprompt
mkdir -p "$AB" logs "$CKROOT"
ts(){ date +%H:%M:%S; }
mdl(){ case "$1" in 1.7b) echo Qwen/Qwen3-1.7B;; 4b) echo Qwen/Qwen3-4B;; 8b) echo Qwen/Qwen3-8B;; *) echo BAD;; esac; }
FAILLOG=logs/gold_vocab.failures; : > "$FAILLOG"
done_cell(){ aws s3 ls "$REG/checkpoint/$1/soft/seed1/checkpoints/" --recursive --region $REGION 2>/dev/null | grep -q adapter_model; }

# $1=PRIV(label+hint value) $2=teacher
run_cell(){ local PRIV="$1" T="$2" M=opd
  local MT=$(mdl "$T"); local CELL=qwen3_${STU}_seeing_${T}_${PRIV}_${M}; local TAG=iclr_${PRIV}_${M}_${T}
  if done_cell "$CELL"; then echo "===== [$CELL] already in registry, skip ====="; return 0; fi
  local OUT=$CKROOT/$TAG; rm -rf "$OUT"; rm -f "$AB"/eval_${TAG}_*.jsonl results/eval_${TAG}_*.jsonl \
        "$AB"/eval_${TAG}_*.json  results/eval_${TAG}_*.json  2>/dev/null

  local TRAINFLAG="--hint $PRIV"           # gold_vocab_xor / gold_vocab ; --tier defaults to 3 (gold-FOL dataset)
  local SRC=""                             # opd = ON-POLICY, no static trace
  local XARG=""; [ "$T" != "$STU" ] && XARG="--teacher-model-path $MT"   # cross-model teacher (4b); self (1.7b) omits
  local TTEMP=""                           # NOT the base+self degenerate corner: gold+vocab teacher != student prompt
  local GMEM=""                            # OOM guard is 8b-only; 1.7b/4b keep the default reservation

  echo; echo "===== [$CELL] train | teacher=$T priv=$PRIV method=$M $(ts) ====="
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 $ACC launch --config_file accelerate.yaml --num_processes 8 \
    --main_process_port 13492 \
    opsd_train.py --model "$MS" --data "$TRAIN" --no-gold-filter \
    $TRAINFLAG $SRC $XARG $TTEMP $GMEM \
    --bs 1 --grad-accum 1 --max-completion $MAXTOK --max-prompt 1536 --teacher-max-prompt 12288 \
    --jsd-clip off --beta 0.0 --temperature $TEMP --seed 1 \
    --lora-targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
    --out "$OUT" --save-steps $SAVE --save-limit 20 --max-steps $STEPS \
    > "logs/${TAG}_train.log" 2>&1
  local nck=$(ls -d "$OUT"/checkpoint-* 2>/dev/null | wc -l)
  echo "[$CELL] $nck checkpoints $(ts)"
  [ "$nck" -ge 1 ] || { echo "FAIL $CELL (0 checkpoints — see logs/${TAG}_train.log)" >> "$FAILLOG"; return 1; }

  # --- STAGE 3: z3 accuracy on every checkpoint, temp 0.7 x 8 samples, 8 ckpts in parallel ---
  echo "----- [$CELL] eval all ckpts: ProverQA-300 x $NS samples @ T=$TEMP $(ts) -----"
  local i=0
  for ck in $(ls -d "$OUT"/checkpoint-* 2>/dev/null | sort -t- -k2 -n); do
    [ -f "$ck/adapter_model.safetensors" ] || continue
    local st=$(basename "$ck" | sed 's/.*-//')
    CUDA_VISIBLE_DEVICES=$((i%8)) $PY eval.py --model "$MS" --adapter "$ck" --data "$TEST" \
      --tag ${TAG}_s${st} --tp 1 --temperature $TEMP --n-samples $NS --max-new $MAXTOK --gpu-mem 0.9 \
      > "logs/eval_${TAG}_s${st}.log" 2>&1 & i=$((i+1)); [ $((i%8)) -eq 0 ] && wait
  done; wait
  mv results/eval_${TAG}_s*.jsonl results/eval_${TAG}_s*.json "$AB/" 2>/dev/null

  local PEAKSTEP=$($PY - "$TAG" "$AB" <<'PYEOF'
import json, glob, re, sys
tag, ab = sys.argv[1], sys.argv[2]
acc = {}
for f in glob.glob(f"{ab}/eval_{tag}_s*.json"):
    st = int(re.search(r'_s(\d+)\.json$', f).group(1))
    acc[st] = json.load(open(f))["answer_correct_mean"]
print(max(acc, key=lambda s: acc[s]) if acc else "")
PYEOF
)
  [ -n "$PEAKSTEP" ] || { echo "FAIL $CELL (no eval summaries)" >> "$FAILLOG"; return 1; }
  echo "[$CELL] peak checkpoint = step $PEAKSTEP $(ts)"
  local PCK="$OUT/checkpoint-$PEAKSTEP"

  # --- STAGE 4: peak checkpoint only -> ProofWriter + FOLIO ---
  echo "----- [$CELL] peak-ckpt evals: ProofWriter-300 / FOLIO-203 $(ts) -----"
  local j=0
  for spec in "pw:$PW" "folio:$FOLIO"; do
    local nm=${spec%%:*} ds=${spec#*:}
    CUDA_VISIBLE_DEVICES=$((j%8)) $PY eval.py --model "$MS" --adapter "$PCK" --data "$ds" \
      --tag ${TAG}_${nm} --tp 1 --temperature $TEMP --n-samples $NS --max-new $MAXTOK --gpu-mem 0.9 \
      > "logs/eval_${TAG}_${nm}.log" 2>&1 & j=$((j+1))
  done; wait
  mv results/eval_${TAG}_pw.jsonl results/eval_${TAG}_folio.jsonl "$AB/" 2>/dev/null
  mv results/eval_${TAG}_pw.json  results/eval_${TAG}_folio.json  "$AB/" 2>/dev/null

  # --- STAGE 5: build stats.json + upload checkpoints & rollouts to the registry cell ---
  $PY build_iclr_stats.py --tag "$TAG" --dir "$AB" --cell "$CELL" --priv "$PRIV" \
      --teacher "$T" --method "$M" --peak-step "$PEAKSTEP" --out /tmp/stats_${TAG}.json || {
        echo "FAIL $CELL (stats build)" >> "$FAILLOG"; return 1; }
  local dst="$REG/checkpoint/$CELL/soft/seed1"
  aws s3 cp /tmp/stats_${TAG}.json "$dst/stats.json" --region $REGION --only-show-errors
  aws s3 cp "$OUT/" "$dst/checkpoints/" --recursive --region $REGION \
    --exclude "*" --include "checkpoint-*/adapter_model.safetensors" --include "checkpoint-*/adapter_config.json" \
    --only-show-errors
  for f in "$AB"/eval_${TAG}_s*.jsonl "$AB"/eval_${TAG}_pw.jsonl "$AB"/eval_${TAG}_folio.jsonl; do
    [ -s "$f" ] && aws s3 cp "$f" "$dst/eval_rollouts/$(basename "$f")" --region $REGION --only-show-errors
  done
  local n_s3=$(aws s3 ls "$dst/checkpoints/" --recursive --region $REGION 2>/dev/null | grep -c adapter_model)
  echo "[$CELL] INGESTED: $n_s3 adapters on S3 (local $nck) $(ts)"
  [ "$n_s3" = "$nck" ] || echo "FAIL $CELL (S3 adapter count $n_s3 != local $nck)" >> "$FAILLOG"
  $PY -c "import json;s=json.load(open('/tmp/stats_${TAG}.json'));m=s['metrics'];print(f\"  z3={m['z3_acc']} pw={m['pw_acc']} folio={m['folio_acc']} pass4={m['pass4']}\")"
  rm -rf "$OUT"     # NVMe hygiene: adapters are on S3 now
}

echo "############################################################"
echo "# GOLD+VOCAB(+XOR) REINFORCEMENT — 2 on-policy OPD cells"
echo "# exp1: 1.7b<-1.7b(self)  priv=gold_vocab_xor"
echo "# exp2: 1.7b<-4b          priv=gold_vocab"
echo "# budget=$MAXTOK  temp=$TEMP x $NS  clip OFF  beta=0  steps=$STEPS  save=$SAVE"
echo "############################################################"
run_cell gold_vocab_xor 1.7b || echo "  [exp1 returned nonzero]"
run_cell gold_vocab     4b   || echo "  [exp2 returned nonzero]"
echo; echo "############ GOLD+VOCAB REINFORCEMENT COMPLETE $(ts) ############"
echo "=== FAILURES ==="; [ -s "$FAILLOG" ] && cat "$FAILLOG" || echo "  none"
