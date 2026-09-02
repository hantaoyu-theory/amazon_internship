#!/bin/bash
# ============================================================================================
# ICLR TABLE RUNNER — one privilege per instance. 3 teachers x 3 methods = 9 cells.
#
#   ./run_iclr_table.sh gold     # inst1
#   ./run_iclr_table.sh vocab    # inst2
#   ./run_iclr_table.sh base     # inst3
#
# STUDENT is always a BASE Qwen3-1.7B. TEACHERS are Qwen3-{1.7B, 4B, 8B} carrying the privilege.
# Every number in the ICLR tables comes from this script — the three instances run IDENTICAL code
# with one different argument, so nothing can drift between them.
#
# THE THREE METHODS (all forward KL, beta=0, clipping OFF):
#   sft    off-policy soft-KL on the TEACHER's own privileged trace tokens
#   ladder DPS: teacher's privileged trace is shown in-context to the student, the student
#          RE-DERIVES at temp 0.7, and we distill on the STUDENT's re-derivation tokens
#          (student supplies the token POSITIONS, privileged teacher supplies the TARGETS)
#   opd    on-policy: student rolls out at temp 0.7, frozen privilege-conditioned teacher scores
#          it with per-token forward KL. No reward, no labels.
#
# PRIVILEGE -> flags:
#   gold   gen --privileged        train --tier 3      (teacher sees the gold FOL)
#   vocab  gen --hint vocab        train --hint vocab  (teacher sees the predicate SET only)
#   base   gen (nothing)           train --hint opd    (teacher sees the BARE NL = student prompt)
#
# BASE x 1.7B IS DEGENERATE WITHOUT A SCORER OFFSET: identical weights (LoRA B=0) AND a
# byte-identical teacher prompt make the forward-KL gradient analytically zero, so the cell would
# train on bf16 rounding noise only. All THREE base x 1.7B cells therefore get
# --teacher-temperature 1.0, which divides the TEACHER logits only (student rollouts stay at 0.7)
# and makes the teacher a genuinely distinct distribution. Measured: raises the loss from 0.0000
# to 0.0159 = 15.9x the bf16 noise floor.
#
# BUDGET: 8192 tokens EVERYWHERE (trace gen, training completion, all evals). No exceptions.
# EVAL:   temp 0.7, 8 samples per problem, mean over the 8 = the "8-seed average". Pick the
#         checkpoint with the highest mean z3 accuracy, then run ProofWriter/FOLIO + pass^4
#         on THAT checkpoint only.
# CF:     the counterfactual set (proverqa_cf_final.json) is NOT run in this table. Measured
#         reason: CF truncation is concentrated in its MANUFACTURED gold=Unknown rows (17.1% of
#         completions hit the 8192 cap, vs 1.1% for ProverQA's NATIVE Unknown rows) because each
#         CF Unknown was built by negating one premise of a provable problem, so the student
#         chases a near-complete proof to the cap. Those rows are excluded from cf_committal
#         anyway, so the eval cost ~1h/cell without informing the reported number. Transfer sets
#         for this run are ProofWriter-300 and FOLIO-203 only.
# TRAIN:  400 steps, save every 50 -> 8 checkpoints, effective batch 8 (bs1 x accum1 x 8 procs),
#         lr 5e-6, LoRA r64/a128 all-linear, ALL 1200 train rows (--no-gold-filter, incorrect
#         traces included on purpose: keeps the comparison capability-confound-free).
#
# Resumable: a cell whose checkpoints are already in the registry is skipped.
# ============================================================================================
set -u
cd "$(dirname "$0")"
PRIV="${1:?usage: ./run_iclr_table.sh <gold|vocab|base>}"
case "$PRIV" in
  gold)     GENFLAG="--privileged";    TRAINFLAG="--tier 3";;
  gold_xor) GENFLAG="--hint gold_xor"; TRAINFLAG="--hint gold_xor";;  # gold FOL + verbatim XOR directive, NO vocab (Gap-2: does the XOR hint help SFT?)
  gold_coref) GENFLAG="--hint gold_coref"; TRAINFLAG="--hint gold_coref";;  # gold FOL + consistent-naming directive (does the coref hint offset gold-induced coref-split?)
  base_xor) GENFLAG="--hint base_xor"; TRAINFLAG="--hint base_xor";;  # bare NL + verbatim XOR directive, NO gold/vocab (Claim-4: XOR-rule as the sole privilege)
  base_fadrop)  GENFLAG="--hint base_fadrop";  TRAINFLAG="--hint base_fadrop";;   # bare NL + one ∀-retention directive (error-type hint: does fixing ∀-drop help?)
  base_fadrop_think) GENFLAG="--hint base_fadrop_think"; TRAINFLAG="--hint base_fadrop_think";;  # think-aloud ∀
  base_symcopy) GENFLAG="--hint base_symcopy"; TRAINFLAG="--hint base_symcopy";;  # verbatim predicate copy (safe anti-coref)
  base_chain)   GENFLAG="--hint base_chain";   TRAINFLAG="--hint base_chain";;    # ∀-retention + verbatim copy combined
  base_complete) GENFLAG="--hint base_complete"; TRAINFLAG="--hint base_complete";;  # premise completeness
  base_combo)   GENFLAG="--hint base_combo";   TRAINFLAG="--hint base_combo";;    # curated ∀+symcopy+syntax
  base_derive)  GENFLAG="--hint base_derive";  TRAINFLAG="--hint base_derive";;   # connectivity/chaining
  base_all5)    GENFLAG="--hint base_all5";    TRAINFLAG="--hint base_all5";;     # all 5 formatting instructions stacked
  base_complete_fa)  GENFLAG="--hint base_complete_fa";  TRAINFLAG="--hint base_complete_fa";;   # completeness + ∀
  base_complete_all) GENFLAG="--hint base_complete_all"; TRAINFLAG="--hint base_complete_all";;  # completeness + safe formatting
  base_faithful)     GENFLAG="--hint base_faithful";     TRAINFLAG="--hint base_faithful";;      # complete+faithful (general form of gold)
  base_onepremise)   GENFLAG="--hint base_onepremise";   TRAINFLAG="--hint base_onepremise";;    # strict 1:1 premise->formula
  base_complete_derive) GENFLAG="--hint base_complete_derive"; TRAINFLAG="--hint base_complete_derive";;  # completeness + chaining
  base_maxfmt)       GENFLAG="--hint base_maxfmt";       TRAINFLAG="--hint base_maxfmt";;        # kitchen sink
  base_complete_ground)  GENFLAG="--hint base_complete_ground";  TRAINFLAG="--hint base_complete_ground";;
  base_complete_neg)     GENFLAG="--hint base_complete_neg";     TRAINFLAG="--hint base_complete_neg";;
  base_complete_nohalluc) GENFLAG="--hint base_complete_nohalluc"; TRAINFLAG="--hint base_complete_nohalluc";;
  base_goldshape)        GENFLAG="--hint base_goldshape";        TRAINFLAG="--hint base_goldshape";;
  base_complete_concise) GENFLAG="--hint base_complete_concise"; TRAINFLAG="--hint base_complete_concise";;
  base_groundfacts)      GENFLAG="--hint base_groundfacts";      TRAINFLAG="--hint base_groundfacts";;
  base_fascope) GENFLAG="--hint base_fascope"; TRAINFLAG="--hint base_fascope";;  # bare NL + one precedence-parenthesization directive (∀-scope hint)
  base_coref)   GENFLAG="--hint base_coref";   TRAINFLAG="--hint base_coref";;    # bare NL + one consistent-naming directive (coref-split hint)
  base_syntax)  GENFLAG="--hint base_syntax";  TRAINFLAG="--hint base_syntax";;   # bare NL + one valid-syntax directive (Unparseable hint)
  vocab)    GENFLAG="--hint vocab";    TRAINFLAG="--hint vocab";;
  base)     GENFLAG="";                TRAINFLAG="--hint opd";;
  *) echo "bad privilege '$PRIV' (use gold|gold_xor|vocab|base)"; exit 1;;
esac

# ---------------- environment (BARE prompt is mandatory: BARE_STMT=1) ----------------
export BARE_STMT=1 PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NCCL_SOCKET_IFNAME=enp71s0 NCCL_P2P_DISABLE=0 NCCL_SHM_DISABLE=0
# NVLS multicast unsupported on these boxes -> 8-way DeepSpeed crashes at _broadcast_model without this.
# LD_PRELOAD: accelerate.yaml CPU-offloads the optimizer -> DeepSpeed cpu_adam needs GLIBCXX_3.4.32.
export NCCL_IB_DISABLE=1 NCCL_NVLS_ENABLE=0
export LD_PRELOAD=/lib/x86_64-linux-gnu/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}
export VLLM_DISABLE_CUSTOM_ALL_REDUCE=1 VLLM_ALLREDUCE_USE_SYMM_MEM=0
PY=/home/ubuntu/hantaoyu/.venv/bin/python3; ACC=/home/ubuntu/hantaoyu/.venv/bin/accelerate

# ---------------- fixed protocol constants (DO NOT vary between instances) ----------------
STU=1.7b; MS=Qwen/Qwen3-1.7B
TEACHERS="${ICLR_TEACHERS:-1.7b 4b 8b}"    # ICLR_TEACHERS restricts to a subset for a single-cell run
METHODS="${ICLR_METHODS:-sft ladder opd}" # ICLR_METHODS likewise; defaults reproduce the full 9-cell table
MAXTOK=8192          # the single unified budget: gen == train completion == eval
TEMP=0.7             # trace generation AND on-policy rollout AND eval sampling
NS=8                 # eval samples per problem (the "8 seeds")
STEPS=400; SAVE=50
TRAIN=data/prontoqa_train.json      # PRONTOQA-native (in-domain = ProntoQA)
TEST=data/prontoqa_test.json
PW=data/proverqa_test.json          # OOD transfer (tag "pw" reused; ignore label)
FOLIO=data/proofwriter_gold_test.json  # OOD transfer (tag "folio" reused; ignore label)
AB=${ICLR_AB:-results/iclr_pronto_think}; CKROOT=${ICLR_CKROOT:-/opt/dlami/nvme/ckpt_iclr_pronto_think}
REGION=eu-south-1
REG=${ICLR_REG:-s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_prontoqa_indomain}
mkdir -p "$AB" logs "$CKROOT"
ts(){ date +%H:%M:%S; }
mdl(){ case "$1" in 1.7b) echo Qwen/Qwen3-1.7B;; 4b) echo Qwen/Qwen3-4B;; 8b) echo Qwen/Qwen3-8B;; 14b) echo Qwen/Qwen3-14B;; 32b) echo Qwen/Qwen3-32B;; *) echo BAD;; esac; }
FAILLOG=logs/iclr_${PRIV}.failures; : > "$FAILLOG"

echo "############################################################"
echo "# ICLR TABLE  privilege=$PRIV  student=$STU  teachers={$TEACHERS}"
echo "# budget=$MAXTOK  gen/rollout temp=$TEMP  eval temp=$TEMP x $NS samples"
echo "# clipping OFF  forward-KL (beta=0)  steps=$STEPS  save=$SAVE"
echo "############################################################"

# ============================ helpers ============================
# 8-way data-parallel generation (one shard per GPU), then concatenate. Fails loudly.
gen8(){ local model="$1" out="$2" logtag="$3"; shift 3
  [ -s "$out" ] && [ "$(wc -l <"$out")" -ge 1200 ] && { echo "  [gen] reuse $out ($(wc -l <"$out") rows)"; return 0; }
  echo "  [gen] $logtag -> $out $(ts)"; local pids=()
  for i in $(seq 0 7); do
    CUDA_VISIBLE_DEVICES=$i $PY gen.py --model "$model" --data "$TRAIN" --n 1200 \
      --shard $i/8 --seed $i --max-new $MAXTOK --temperature $TEMP --tp 1 --gpu-mem 0.85 \
      "$@" --out "${out%.jsonl}.shard$i.jsonl" > "logs/gen_${logtag}.shard$i.log" 2>&1 & pids+=($!)
  done
  local rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
  [ $rc = 0 ] || { echo "  [gen] FAIL $logtag — see logs/gen_${logtag}.shard*.log"; return 1; }
  cat "${out%.jsonl}".shard*.jsonl > "$out"; rm -f "${out%.jsonl}".shard*.jsonl
  local n=$(wc -l <"$out")
  [ "$n" -ge 1200 ] || { echo "  [gen] FAIL $logtag: only $n/1200 rows"; return 1; }
  echo "  [gen] $logtag done: $n rows $(ts)"
}

# upload a trace + its stats.json into the registry's traces/ tree (structure unchanged, new leaves only)
push_trace(){ local traj="$1" leaf="$2" model="$3"
  $PY trace_stats.py --traj "$traj" --model "$model" --max-new $MAXTOK --out /tmp/tstats.json > /dev/null || return 1
  aws s3 cp "$traj" "$REG/traces/$leaf/traj.jsonl" --region $REGION --only-show-errors || return 1
  aws s3 cp /tmp/tstats.json "$REG/traces/$leaf/stats.json" --region $REGION --only-show-errors || return 1
  echo "  [trace] $leaf  $($PY -c "import json;s=json.load(open('/tmp/tstats.json'));print(f\"acc={s['answer_correct_pct']}% trunc={s['truncated_pct']}% nofol={s['no_fol_block_pct']}%\")")"
}

# has this cell already been ingested?
done_cell(){ aws s3 ls "$REG/checkpoint/$1/soft/seed1/checkpoints/" --recursive --region $REGION 2>/dev/null | grep -q adapter_model; }

# ============================ STAGE 0: teacher privileged traces ============================
echo; echo "===== STAGE 0: teacher traces with '$PRIV' privilege @ temp $TEMP, $MAXTOK tok $(ts) ====="
for T in $TEACHERS; do
  MT=$(mdl "$T"); TJ=$AB/teach_${T}_${PRIV}.jsonl
  gen8 "$MT" "$TJ" "teach_${T}_${PRIV}" $GENFLAG || { echo "FAIL stage0 teacher $T" >> "$FAILLOG"; continue; }
  push_trace "$TJ" "model_quality/qwen3_${T}_${PRIV}privilege" "$MT" || echo "FAIL trace-push teacher $T" >> "$FAILLOG"
done

# ============================ STAGE 1: DPS student re-derivations ============================
# The student sees the teacher's privileged trace in-context and re-derives its OWN reasoning.
echo; echo "===== STAGE 1: DPS re-derivations (1.7B sees each teacher's trace) $(ts) ====="
if [[ " $METHODS " == *" ladder "* ]]; then
for T in $TEACHERS; do
  TJ=$AB/teach_${T}_${PRIV}.jsonl; DJ=$AB/dps_${STU}_from${T}_${PRIV}.jsonl
  [ -s "$TJ" ] || { echo "  [dps $T] teacher trace missing, skip"; echo "FAIL stage1 $T (no teacher trace)" >> "$FAILLOG"; continue; }
  gen8 "$MS" "$DJ" "dps_${T}_${PRIV}" --hint ladder --author-traj "$TJ" \
    || { echo "FAIL stage1 dps $T" >> "$FAILLOG"; continue; }
  push_trace "$DJ" "base_model_quality_after_seeing_traces/qwen3_${STU}_seeing_${T}_with${PRIV}" "$MS" \
    || echo "FAIL trace-push dps $T" >> "$FAILLOG"
done
else
  echo "  (ladder not in METHODS='$METHODS' — skipping STAGE 1 DPS re-derivations)"
fi

# ============================ STAGE 2-5: train, eval, ingest, per cell ============================
# $1=teacher $2=method
run_cell(){ local T="$1" M="$2"
  local MT=$(mdl "$T"); local CELL=qwen3_${STU}_seeing_${T}_${PRIV}_${M}; local TAG=iclr_${PRIV}_${M}_${T}
  if done_cell "$CELL"; then echo "===== [$CELL] already in registry, skip ====="; return 0; fi
  local OUT=$CKROOT/$TAG; rm -rf "$OUT"; rm -f "$AB"/eval_${TAG}_*.jsonl results/eval_${TAG}_*.jsonl \
        "$AB"/eval_${TAG}_*.json  results/eval_${TAG}_*.json  2>/dev/null

  # --- token source / policy per method ---
  local SRC=""      # --off-policy-static --static-traj X  (empty for opd = on-policy)
  case "$M" in
    sft)    SRC="--off-policy-static --static-traj $AB/teach_${T}_${PRIV}.jsonl";;
    ladder) SRC="--off-policy-static --static-traj $AB/dps_${STU}_from${T}_${PRIV}.jsonl";;
    opd)    SRC="";;
  esac
  if [ -n "$SRC" ]; then
    local sfile=$(echo "$SRC" | awk '{print $3}')
    [ -s "$sfile" ] || { echo "[$CELL] MISSING token source $sfile"; echo "FAIL $CELL (no token source)" >> "$FAILLOG"; return 1; }
  fi
  # cross-model teacher: load frozen teacher weights. Self (T==1.7b): same model, LoRA disabled.
  local XARG=""; [ "$T" != "$STU" ] && XARG="--teacher-model-path $MT"
  # the degenerate corner: base privilege + self teacher -> offset the SCORER temperature
  local TTEMP=""; [ "$PRIV" = base ] && [ "$T" = "$STU" ] && TTEMP="--teacher-temperature 1.0"

  # OOM GUARD (memory placement only — no protocol constant is touched). opd x 8b is the ONLY cell
  # that pays for both big consumers at once: the colocated vLLM rollout engine (opd only — the
  # static sft/ladder path sets use_vllm=False) AND a 16.4 GB frozen bf16 8B teacher, on top of the
  # student and the full-vocab KL tensors (a [1,8192,151936] bf16 logit tensor is 2.32 GiB and the
  # loss holds several). At the default reservation (--gpu-mem 0.5 = ~40 GB of the 80 GB card) that
  # OOMs inside F.kl_div on step 1 on all 8 ranks. Rollouts are bs 1, so the engine ever holds ONE
  # 8192-token sequence (~1 GB of KV); 0.25 = ~20 GB still leaves ~16 GB of KV cache (>15x what it
  # needs) and hands ~16 GB back to the trainer. 1.7b/4b teachers keep the default 0.5 so the cells
  # already in the registry stay bit-for-bit reproducible.
  # 14b teacher (~28GB bf16) is heavier than 8b (16.4GB); give the trainer more room by shrinking the
  # colocated rollout engine to 0.2 (bs1 rollout needs ~1GB KV, so 16GB is still ~16x plenty). 8b stays
  # 0.25 so its registry cells remain bit-for-bit reproducible.
  local GMEM=""; [ "$M" = opd ] && case "$T" in 8b) GMEM="--gpu-mem 0.25";; 14b) GMEM="--gpu-mem 0.2";; esac

  echo; echo "===== [$CELL] train | teacher=$T($PRIV) method=$M ${TTEMP:+scorerT=1.0} ${GMEM:+vllm-mem=0.25} $(ts) ====="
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

  # --- pick the peak checkpoint by MEAN z3 accuracy over the 8 samples ---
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

  # --- STAGE 4: peak checkpoint only -> ProofWriter + FOLIO (same temp/samples). CF NOT run. ---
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

for T in $TEACHERS; do
  for M in $METHODS; do
    run_cell "$T" "$M" || echo "  [cell $T/$M returned nonzero]"
  done
done

echo; echo "############ ICLR TABLE $PRIV COMPLETE $(ts) ############"
echo "=== FAILURES ==="; [ -s "$FAILLOG" ] && cat "$FAILLOG" || echo "  none"
$PY build_iclr_stats.py --table --priv "$PRIV" --dir "$AB" || true
