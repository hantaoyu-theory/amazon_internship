#!/bin/bash
# ============================================================================================
# ICLR PROOFWRITER-NATIVE TABLE RUNNER — one TEACHER per instance. 2 privileges x 3 methods = 6 cells.
#
#   ./run_iclr_table_pw.sh 1.7b    # inst2  (1.7B teacher, gold+base)
#   ./run_iclr_table_pw.sh 4b      # inst3  (4B  teacher, gold+base)
#
# This is the EXACT same experiment as run_iclr_table.sh, but TRAINED AND EVALUATED IN-DOMAIN ON
# PROOFWRITER instead of ProverQA. Everything else (8192 budget, temp 0.7, 8 eval samples, 400 steps
# save-50, forward-KL beta 0, clipping off, ALL 1200 rows, BARE_STMT=1, LoRA r64/a128 all-linear) is
# identical, so the two datasets differ only in the training/eval corpus. Purpose: confirm the OPD
# coreference-split liability replicates on a SECOND in-domain dataset. ProofWriter is XOR/⊕-FREE, so
# the dropped-⊕ marker is inert here and coref-split carries the story cleanly.
#
# STUDENT is always a BASE Qwen3-1.7B. TEACHER is the SINGLE model named by the argument, carrying
# each privilege. inst2 and inst3 run IDENTICAL code with a different teacher, so nothing can drift.
#
# THE THREE METHODS (all forward KL, beta=0, clipping OFF):
#   sft    off-policy soft-KL on the TEACHER's own privileged trace tokens
#   ladder DPS: teacher's privileged trace is shown in-context to the student, the student
#          RE-DERIVES at temp 0.7, and we distill on the STUDENT's re-derivation tokens
#   opd    on-policy: student rolls out at temp 0.7, frozen privilege-conditioned teacher scores
#          it with per-token forward KL. No reward, no labels.
#
# PRIVILEGE -> flags (vocab is DROPPED for this run — only gold and base):
#   gold   gen --privileged        train --tier 3      (teacher sees the gold FOL)
#   base   gen (nothing)           train --hint opd    (teacher sees the BARE NL = student prompt)
#
# BASE x 1.7B IS DEGENERATE WITHOUT A SCORER OFFSET (only hits inst2's base cells): identical weights
# (LoRA B=0) AND a byte-identical teacher prompt make the forward-KL gradient analytically zero, so the
# cell would train on bf16 rounding noise only. Those cells get --teacher-temperature 1.0, which
# divides the TEACHER logits only (student rollouts stay 0.7) and makes the teacher a distinct
# distribution. inst3 (4B teacher) never hits this: a 4B teacher is a different model from the student.
#
# BUDGET: 8192 tokens EVERYWHERE (trace gen, training completion, all evals). No exceptions.
# EVAL:   temp 0.7, 8 samples per problem, mean over the 8 = the "8-seed average". Pick the checkpoint
#         with the highest mean z3 accuracy on ProofWriter-300, then run the OOD-transfer flip
#         (ProverQA-300 + FOLIO-203) + pass^4 on THAT checkpoint only.
#   NOTE: the OOD flip is REVERSED vs run_iclr_table.sh. There, ProverQA is in-domain and ProofWriter
#         is the transfer set; here ProofWriter is in-domain and ProverQA is the transfer set. FOLIO
#         stays OOD in both. The ProverQA-transfer number lands in stats.json as `pq_acc`.
# TRAIN:  400 steps, save every 50 -> 8 checkpoints, effective batch 8 (bs1 x accum1 x 8 procs),
#         lr 5e-6, LoRA r64/a128 all-linear, ALL 1200 train rows (--no-gold-filter, incorrect
#         traces included on purpose: keeps the comparison capability-confound-free).
#
# Registry/checkpoints/results live in SEPARATE paths from the ProverQA run so nothing collides:
#   registry qwen3_prontoqa_indomain   ckpt /opt/dlami/nvme/ckpt_iclr_pronto   results results/iclr_pronto
#
# Resumable: a cell whose checkpoints are already in the registry is skipped.
# ============================================================================================
set -u
cd "$(dirname "$0")"
TEACHER="${1:?usage: ./run_iclr_table_pw.sh <1.7b|4b>}"
case "$TEACHER" in 1.7b|4b|8b|14b|32b) ;; *) echo "bad teacher '$TEACHER' (use 1.7b|4b|8b|14b|32b)"; exit 1;; esac

# privilege -> (gen flag, train flag). vocab intentionally omitted for this run.
genflag_for(){  case "$1" in gold) echo "--privileged";; base) echo "";; base_xor|base_syntax|base_coref|base_verbatim|base_fadrop|base_fascope) echo "--hint $1";; *) echo BAD;; esac; }
trainflag_for(){ case "$1" in gold) echo "--tier 3";;    base) echo "--hint opd";; base_xor|base_syntax|base_coref|base_verbatim|base_fadrop|base_fascope) echo "--hint $1";; *) echo BAD;; esac; }

# ---------------- environment (BARE prompt is mandatory: BARE_STMT=1) ----------------
export BARE_STMT=1 PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NCCL_SOCKET_IFNAME=enp71s0 NCCL_P2P_DISABLE=0 NCCL_SHM_DISABLE=0
# NVLS multicast unsupported on this box -> 8-way DeepSpeed crashes at _broadcast_model (ncclUnhandledCudaError)
# without this. LD_PRELOAD: accelerate.yaml CPU-offloads the optimizer -> DeepSpeed cpu_adam needs GLIBCXX_3.4.32.
# (This block is in run_iclr_table.sh / _folio.sh but was missing from this PW copy.)
export NCCL_IB_DISABLE=1 NCCL_NVLS_ENABLE=0
export LD_PRELOAD=/lib/x86_64-linux-gnu/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}
export VLLM_DISABLE_CUSTOM_ALL_REDUCE=1 VLLM_ALLREDUCE_USE_SYMM_MEM=0
PY=/home/ubuntu/hantaoyu/.venv/bin/python3; ACC=/home/ubuntu/hantaoyu/.venv/bin/accelerate

# ---------------- fixed protocol constants (DO NOT vary between instances) ----------------
STU=1.7b; MS=Qwen/Qwen3-1.7B
PRIVS="${PRONTO_PRIVS:-gold base}"    # vocab dropped for this run; PRONTO_PRIVS overrides (e.g. base_xor)
MAXTOK=8192          # the single unified budget: gen == train completion == eval
TEMP=0.7             # trace generation AND on-policy rollout AND eval sampling
NS=8                 # eval samples per problem (the "8 seeds")
STEPS=400; SAVE=50
TRAIN=data/prontoqa_train.json    # IN-DOMAIN training corpus (1200 rows)
TEST=data/prontoqa_test.json      # IN-DOMAIN test (peak selection, 300 rows)
PQ=data/proverqa_test.json                # OOD transfer flip (300 rows)
PWTEST=data/proofwriter_gold_test.json    # OOD transfer (300 rows; ProntoQA->PW). FOLIO dropped from paper.
AB=${ICLR_AB:-results/iclr_pronto}; CKROOT=${ICLR_CKROOT:-/opt/dlami/nvme/ckpt_iclr_pronto}
REGION=eu-south-1
REG=${ICLR_REG:-s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_prontoqa_indomain}
mkdir -p "$AB" logs "$CKROOT"
ts(){ date +%H:%M:%S; }
mdl(){ case "$1" in 1.7b) echo Qwen/Qwen3-1.7B;; 4b) echo Qwen/Qwen3-4B;; 8b) echo Qwen/Qwen3-8B;; 14b) echo Qwen/Qwen3-14B;; 32b) echo Qwen/Qwen3-32B;; *) echo BAD;; esac; }
FAILLOG=logs/iclr_pronto_${TEACHER}.failures; : > "$FAILLOG"
T="$TEACHER"; MT=$(mdl "$T")

echo "############################################################"
echo "# ICLR PRONTOQA TABLE  teacher=$T  student=$STU  privileges={$PRIVS}"
echo "# in-domain=ProntoQA  (OOD skipped for main-table column)"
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
  $PY trace_stats.py --traj "$traj" --model "$model" --max-new $MAXTOK --out /tmp/tstats_pw.json > /dev/null || return 1
  aws s3 cp "$traj" "$REG/traces/$leaf/traj.jsonl" --region $REGION --only-show-errors || return 1
  aws s3 cp /tmp/tstats_pw.json "$REG/traces/$leaf/stats.json" --region $REGION --only-show-errors || return 1
  echo "  [trace] $leaf  $($PY -c "import json;s=json.load(open('/tmp/tstats_pw.json'));print(f\"acc={s['answer_correct_pct']}% trunc={s['truncated_pct']}% nofol={s['no_fol_block_pct']}%\")")"
}

# has this cell already been ingested?
done_cell(){ aws s3 ls "$REG/checkpoint/$1/soft/seed${SEED:-1}/checkpoints/" --recursive --region $REGION 2>/dev/null | grep -q adapter_model; }

# ============================ STAGE 0: teacher privileged traces ============================
echo; echo "===== STAGE 0: teacher($T) traces for {$PRIVS} @ temp $TEMP, $MAXTOK tok $(ts) ====="
for P in $PRIVS; do
  TJ=$AB/teach_${T}_${P}.jsonl
  gen8 "$MT" "$TJ" "teach_${T}_${P}" $(genflag_for "$P") || { echo "FAIL stage0 teacher $T $P" >> "$FAILLOG"; continue; }
  push_trace "$TJ" "model_quality/qwen3_${T}_${P}privilege" "$MT" || echo "FAIL trace-push teacher $T $P" >> "$FAILLOG"
done

# ============================ STAGE 1: DPS student re-derivations ============================
# The student sees the teacher's privileged trace in-context and re-derives its OWN reasoning.
echo; echo "===== STAGE 1: DPS re-derivations (1.7B sees the $T teacher's trace) $(ts) ====="
if [[ " ${ICLR_METHODS:-sft ladder opd} " == *" ladder "* ]]; then
for P in $PRIVS; do
  TJ=$AB/teach_${T}_${P}.jsonl; DJ=$AB/dps_${STU}_from${T}_${P}.jsonl
  [ -s "$TJ" ] || { echo "  [dps $P] teacher trace missing, skip"; echo "FAIL stage1 $P (no teacher trace)" >> "$FAILLOG"; continue; }
  gen8 "$MS" "$DJ" "dps_${T}_${P}" --hint ladder --author-traj "$TJ" \
    || { echo "FAIL stage1 dps $P" >> "$FAILLOG"; continue; }
  push_trace "$DJ" "base_model_quality_after_seeing_traces/qwen3_${STU}_seeing_${T}_with${P}" "$MS" \
    || echo "FAIL trace-push dps $P" >> "$FAILLOG"
done
else echo "  (STAGE 1 DPS skipped — ladder not in ICLR_METHODS)"; fi

# ============================ STAGE 2-5: train, eval, ingest, per cell ============================
# $1=privilege $2=method   (teacher T is fixed by the script argument)
run_cell(){ local P="$1" M="$2"
  local CELL=qwen3_${STU}_seeing_${T}_${P}_${M}; local TAG=iclr_pronto_${P}_${M}_${T}
  if done_cell "$CELL"; then echo "===== [$CELL] already in registry, skip ====="; return 0; fi
  local OUT=$CKROOT/$TAG; rm -rf "$OUT"; rm -f "$AB"/eval_${TAG}_*.jsonl results/eval_${TAG}_*.jsonl \
        "$AB"/eval_${TAG}_*.json  results/eval_${TAG}_*.json  2>/dev/null

  local TRAINFLAG=$(trainflag_for "$P")

  # --- token source / policy per method ---
  local SRC=""      # --off-policy-static --static-traj X  (empty for opd = on-policy)
  case "$M" in
    sft)    SRC="--off-policy-static --static-traj $AB/teach_${T}_${P}.jsonl";;
    ladder) SRC="--off-policy-static --static-traj $AB/dps_${STU}_from${T}_${P}.jsonl";;
    opd)    SRC="";;
  esac
  if [ -n "$SRC" ]; then
    local sfile=$(echo "$SRC" | awk '{print $3}')
    [ -s "$sfile" ] || { echo "[$CELL] MISSING token source $sfile"; echo "FAIL $CELL (no token source)" >> "$FAILLOG"; return 1; }
  fi
  # cross-model teacher: load frozen teacher weights. Self (T==1.7b): same model, LoRA disabled.
  local XARG=""; [ "$T" != "$STU" ] && XARG="--teacher-model-path $MT"
  # the degenerate corner: base privilege + self teacher (inst2 only) -> offset the SCORER temperature
  local TTEMP=""; [ "$P" = base ] && [ "$T" = "$STU" ] && TTEMP="--teacher-temperature 1.0"
  # OOM GUARD (memory placement only): opd colocates a vLLM rollout engine with a frozen teacher; only
  # the 8B teacher needs the reservation cut. 1.7B/4B teachers use the default 0.5 for bit-for-bit
  # reproducibility with the ProverQA run. This never fires here (T is 1.7b or 4b); kept for parity.
  local GMEM=""; [ "$M" = opd ] && case "$T" in 8b) GMEM="--gpu-mem 0.25";; 14b) GMEM="--gpu-mem 0.2";; esac

  echo; echo "===== [$CELL] train | teacher=$T($P) method=$M ${TTEMP:+scorerT=1.0} ${GMEM:+vllm-mem=0.25} $(ts) ====="
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 $ACC launch --config_file accelerate.yaml --num_processes 8 \
    --main_process_port 13494 \
    opsd_train.py --model "$MS" --data "$TRAIN" --no-gold-filter \
    $TRAINFLAG $SRC $XARG $TTEMP $GMEM \
    --bs 1 --grad-accum 1 --max-completion $MAXTOK --max-prompt 1536 --teacher-max-prompt 12288 \
    --jsd-clip off --beta 0.0 --temperature $TEMP --seed ${SEED:-1} \
    --lora-targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
    --out "$OUT" --save-steps $SAVE --save-limit 20 --max-steps $STEPS \
    > "logs/${TAG}_train.log" 2>&1
  local nck=$(ls -d "$OUT"/checkpoint-* 2>/dev/null | wc -l)
  echo "[$CELL] $nck checkpoints $(ts)"
  [ "$nck" -ge 1 ] || { echo "FAIL $CELL (0 checkpoints — see logs/${TAG}_train.log)" >> "$FAILLOG"; return 1; }

  # --- STAGE 3: z3 accuracy on every checkpoint, temp 0.7 x 8 samples, 8 ckpts in parallel ---
  echo "----- [$CELL] eval all ckpts: ProofWriter-300 x $NS samples @ T=$TEMP $(ts) -----"
  local i=0
  for ck in $(ls -d "$OUT"/checkpoint-* 2>/dev/null | sort -t- -k2 -n); do
    [ -f "$ck/adapter_model.safetensors" ] || continue
    local st=$(basename "$ck" | sed 's/.*-//')
    CUDA_VISIBLE_DEVICES=$((i%8)) $PY eval.py --model "$MS" --adapter "$ck" --data "$TEST" \
      --tag ${TAG}_s${st} --tp 1 --temperature $TEMP --n-samples $NS --max-new $MAXTOK --gpu-mem 0.9 \
      > "logs/eval_${TAG}_s${st}.log" 2>&1 & i=$((i+1)); [ $((i%8)) -eq 0 ] && wait
  done; wait
  mv results/eval_${TAG}_s*.jsonl results/eval_${TAG}_s*.json "$AB/" 2>/dev/null

  # --- pick the peak checkpoint by MEAN z3 accuracy over the 8 samples (on ProofWriter-300) ---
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

  # --- STAGE 4: peak checkpoint only -> OOD-transfer flip: ProverQA-300 + ProofWriter-300 (same temp/samples) ---
  echo "----- [$CELL] peak-ckpt OOD transfer: ProverQA-300 / ProofWriter-300 $(ts) -----"
  local j=0
  for spec in "pq:$PQ" "pw:$PWTEST"; do
    local nm=${spec%%:*} ds=${spec#*:}
    CUDA_VISIBLE_DEVICES=$((j%8)) $PY eval.py --model "$MS" --adapter "$PCK" --data "$ds" \
      --tag ${TAG}_${nm} --tp 1 --temperature $TEMP --n-samples $NS --max-new $MAXTOK --gpu-mem 0.9 \
      > "logs/eval_${TAG}_${nm}.log" 2>&1 & j=$((j+1))
  done; wait
  mv results/eval_${TAG}_pq.jsonl results/eval_${TAG}_pw.jsonl "$AB/" 2>/dev/null
  mv results/eval_${TAG}_pq.json  results/eval_${TAG}_pw.json  "$AB/" 2>/dev/null

  # --- STAGE 5: build stats.json + upload checkpoints & rollouts to the registry cell ---
  # build_iclr_stats.py reads eval_{tag}_pq.json into pq_acc (the OOD-ProverQA transfer) and
  # eval_{tag}_folio.json into folio_acc; pw_acc is null here (ProofWriter is the in-domain z3 set).
  $PY build_iclr_stats.py --tag "$TAG" --dir "$AB" --cell "$CELL" --priv "$P" \
      --teacher "$T" --method "$M" --peak-step "$PEAKSTEP" --out /tmp/stats_${TAG}.json || {
        echo "FAIL $CELL (stats build)" >> "$FAILLOG"; return 1; }
  local dst="$REG/checkpoint/$CELL/soft/seed${SEED:-1}"
  aws s3 cp /tmp/stats_${TAG}.json "$dst/stats.json" --region $REGION --only-show-errors
  aws s3 cp "$OUT/" "$dst/checkpoints/" --recursive --region $REGION \
    --exclude "*" --include "checkpoint-*/adapter_model.safetensors" --include "checkpoint-*/adapter_config.json" \
    --only-show-errors
  for f in "$AB"/eval_${TAG}_s*.jsonl "$AB"/eval_${TAG}_pq.jsonl "$AB"/eval_${TAG}_pw.jsonl; do
    [ -s "$f" ] && aws s3 cp "$f" "$dst/eval_rollouts/$(basename "$f")" --region $REGION --only-show-errors
  done
  local n_s3=$(aws s3 ls "$dst/checkpoints/" --recursive --region $REGION 2>/dev/null | grep -c adapter_model)
  echo "[$CELL] INGESTED: $n_s3 adapters on S3 (local $nck) $(ts)"
  [ "$n_s3" = "$nck" ] || echo "FAIL $CELL (S3 adapter count $n_s3 != local $nck)" >> "$FAILLOG"
  $PY -c "import json;s=json.load(open('/tmp/stats_${TAG}.json'));m=s['metrics'];print(f\"  z3(Pronto)={m['z3_acc']} pq(OOD)={m['pq_acc']} pw(OOD)={m['pw_acc']} pass4={m['pass4']}\")"
  rm -rf "$OUT"     # NVMe hygiene: adapters are on S3 now
}

for P in $PRIVS; do
  for M in ${ICLR_METHODS:-sft ladder opd}; do
    run_cell "$P" "$M" || echo "  [cell $P/$M returned nonzero]"
  done
done

echo; echo "############ PW TABLE $TEACHER COMPLETE $(ts) ############"
echo "=== FAILURES ==="; [ -s "$FAILLOG" ] && cat "$FAILLOG" || echo "  none"
# compact per-cell summary (z3 on ProofWriter, ProverQA-transfer, FOLIO-transfer, pass^4)
$PY - "$TEACHER" <<'PYEOF' || true
import json, sys
T = sys.argv[1]
print(f"\n=== ProntoQA-native table (teacher={T}, student=1.7B) ===")
print(f"{'priv/method':<16}{'z3(Pron)':>9}{'pq(OOD)':>9}{'pw(OOD)':>9}{'pass^4':>9}")
for P in ("gold", "base"):
    for M in ("sft", "ladder", "opd"):
        try:
            m = json.load(open(f"/tmp/stats_iclr_pronto_{P}_{M}_{T}.json"))["metrics"]
            row = [m.get(k) for k in ("z3_acc", "pq_acc", "pw_acc", "pass4")]
            print(f"{P+'/'+M:<16}" + "".join(f"{(v if v is not None else '--'):>9}" for v in row))
        except FileNotFoundError:
            print(f"{P+'/'+M:<16}" + "".join(f"{'--':>9}" for _ in range(4)))
PYEOF
