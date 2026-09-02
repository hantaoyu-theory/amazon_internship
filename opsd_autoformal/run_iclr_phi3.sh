#!/bin/bash
# ============================================================================================
# ICLR OLMo CROSS-FAMILY RUNNER — second-family / second-student generalization.
#
#   ICLR_TEACHERS=7b  ICLR_METHODS="sft opd" ./run_iclr_olmo.sh base_coref   # 7B-self coref CD+OPCD
#   ICLR_TEACHERS=32b ICLR_METHODS=sft       ./run_iclr_olmo.sh base_coref   # 32B-teacher coref CD
#   ICLR_TEACHERS=7b  ICLR_METHODS="sft opd" ./run_iclr_olmo.sh base         # base reference cells
#
# PURPOSE: replicate the CORE claim (OPCD transfers a formatting instruction better than CD) on a
# DIFFERENT family AND a DIFFERENT (larger) student, to kill the "single Qwen3-1.7B student" reviewer
# concern. STUDENT is a base OLMo-3-7B-Think; TEACHERS are OLMo-3-{7B,32B}-Think. We run COREF ONLY
# (base_coref) + base, methods CD (sft) and OPCD (opd). This is IDENTICAL protocol to
# run_iclr_table.sh (BARE_STMT=1 / 8192 / temp 0.7 / 8-sample / 400-step save-50 / forward-KL beta 0 /
# LoRA r64-a128 all-linear / --no-gold-filter) so only the model family/student differ.
#
# ISOLATED VENV: OLMo-3 is model_type=olmo3 (Olmo3ForCausalLM) and needs transformers>=4.57 + an
# olmo3-capable vllm. That stack is NOT compatible with the Qwen venv (transformers 4.56.2 / vllm
# 0.8.4), so this runner uses a SEPARATE venv at $OLMO_VENV (default /home/ubuntu/hantaoyu/.venv_olmo).
# The Qwen venv is never touched. Verified zero shared-code edits needed: OLMo uses ChatML + <think>
# (thinking always-on), enable_thinking=True is accepted-and-ignored, LoRA targets are the same 7 proj
# modules, and 7B/32B share the tokenizer (vocab 100278) so OPD token-id scoring works.
#
# 32B TEACHER MEMORY (CORRECTED): a frozen 64 GB bf16 32B teacher cannot colocate with the 7B student on
# one 80 GB card for EITHER method. soft-KL CD ALSO needs the teacher's logits resident over the static
# trace (VERIFIED: 32b+sft OOM'd at ~76.5 GB = 64+14), not just OPCD's on-policy scoring. So BOTH 32B
# methods REQUIRE a served teacher via OLMO_TEACHER_URL (serve OLMo-3-32B-Think `vllm serve --tp 2` on 2
# GPUs, train the 7B student on the other 6 with NPROC=6 TRAIN_GPUS=0,1,2,3,4,5). CD-served is UNVERIFIED
# (check opsd_train scores static-trace tokens against --teacher-url). 7B teacher/self colocates fine —
# that (ICLR_TEACHERS=7b) is the recommended, validated cross-family cell; do it first.
# ============================================================================================
set -u
cd "$(dirname "$0")"
PRIV="${1:?usage: ./run_iclr_phi3.sh <gold|base_coref|base>}"
case "$PRIV" in
  gold)         GENFLAG="--privileged";         TRAINFLAG="--tier 3";;            # +Gold  (gold-FOL privilege)
  base_syntax)  GENFLAG="--hint base_syntax";   TRAINFLAG="--hint base_syntax";;  # +Unpars (valid-syntax directive)
  base_xor)     GENFLAG="--hint base_xor";      TRAINFLAG="--hint base_xor";;     # +XOR   (XOR-rule directive)
  base_fadrop)  GENFLAG="--hint base_fadrop";   TRAINFLAG="--hint base_fadrop";;  # +∀-drop (∀-retention directive)
  base_fascope) GENFLAG="--hint base_fascope";  TRAINFLAG="--hint base_fascope";; # +∀-scope (precedence-parenthesization)
  base_coref)   GENFLAG="--hint base_coref";    TRAINFLAG="--hint base_coref";;   # +Coref (consistent-naming directive)
  base)         GENFLAG="";                     TRAINFLAG="--hint opd";;          # no-privilege reference (the Δ baseline)
  *) echo "bad privilege '$PRIV' (gold|base_syntax|base_xor|base_fadrop|base_fascope|base_coref|base)"; exit 1;;
esac

# ---------------- environment (BARE prompt is mandatory: BARE_STMT=1) ----------------
OLMO_VENV="${OLMO_VENV:-/home/ubuntu/hantaoyu/.venv_olmo}"
export BARE_STMT=1 PATH=$OLMO_VENV/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NCCL_SOCKET_IFNAME=enp71s0 NCCL_P2P_DISABLE=0 NCCL_SHM_DISABLE=0
export NCCL_IB_DISABLE=1 NCCL_NVLS_ENABLE=0
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=3600  # served-teacher long-context prompt_logprobs can exceed the default 480s NCCL watchdog
export LD_PRELOAD=/lib/x86_64-linux-gnu/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}
export VLLM_DISABLE_CUSTOM_ALL_REDUCE=1 VLLM_ALLREDUCE_USE_SYMM_MEM=0
PY=$OLMO_VENV/bin/python3; ACC=$OLMO_VENV/bin/accelerate
[ -x "$PY" ] || { echo "!! OLMo venv missing at $OLMO_VENV — build it first (see INSTRUCTIONS_olmo.md)"; exit 2; }
# served-teacher hooks (for 32B OPCD: the 64GB teacher runs as a separate vllm server, student trains on
# the remaining GPUs). Defaults reproduce the colocated 8-GPU path exactly.
NPROC="${NPROC:-8}"; TRAIN_GPUS="${TRAIN_GPUS:-0,1,2,3,4,5,6,7}"
EVAL_GPUS="${EVAL_GPUS:-0,1,2,3,4,5,6,7}"; EVAL_ARR=(${EVAL_GPUS//,/ }); NEVAL=${#EVAL_ARR[@]}  # eval sweep GPU set (use 0-5 when 6-7 serve the 32B teacher)
OLMO_TEACHER_URL="${OLMO_TEACHER_URL:-}"   # e.g. http://0.0.0.0:8020 (a `vllm serve OLMo-3-32B-Think --tp 2`)

# ---------------- fixed protocol constants (Phi-3 cross-family) ----------------
STU=mini; MS=microsoft/Phi-3-mini-128k-instruct
TEACHERS="${ICLR_TEACHERS:-medium mini}"   # capable 14B teacher, then mini (self-distillation)
METHODS="${ICLR_METHODS:-sft opd}"         # CD then OPCD
MAXTOK=8192; TEMP=0.7; NS=8; STEPS=400; SAVE=50   # Phi-3 is NON-reasoning (no <think>) -> short outputs, 8192 ample & fast
TRAIN=data/proverqa_train.json
TEST=data/proverqa_test.json
PW=data/proofwriter_gold_test.json
PRONTO=data/prontoqa_test.json
AB=${ICLR_AB:-results/iclr_phi3}; CKROOT=${ICLR_CKROOT:-/opt/dlami/nvme/ckpt_iclr_phi3}
REGION=eu-south-1
REG=${ICLR_REG:-s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/phi3_proverqa_indomain}
mkdir -p "$AB" logs "$CKROOT"
ts(){ date +%H:%M:%S; }
mdl(){ case "$1" in mini) echo microsoft/Phi-3-mini-128k-instruct;; medium) echo microsoft/Phi-3-medium-128k-instruct;; *) echo BAD;; esac; }
# both Phi-3 teachers colocate (mini 3.8B; medium 14B ~28GB fits one 80GB card) -> tp=1 for gen.
gtp(){ echo 1; }
FAILLOG=logs/phi3_${PRIV}.failures; : > "$FAILLOG"

echo "############################################################"
echo "# ICLR OLMo  privilege=$PRIV  student=$STU (OLMo-3-7B-Think)  teachers={$TEACHERS}  venv=$OLMO_VENV"
echo "# budget=$MAXTOK  temp=$TEMP x $NS  forward-KL beta0  steps=$STEPS  registry=$REG"
echo "############################################################"

# ============================ helpers ============================
# 8-way data-parallel generation. TP per shard depends on model size (32B needs TP2 -> 4 shards on 8 GPUs).
gen8(){ local model="$1" out="$2" logtag="$3" tp="$4"; shift 4
  [ -s "$out" ] && [ "$(wc -l <"$out")" -ge 1200 ] && { echo "  [gen] reuse $out ($(wc -l <"$out") rows)"; return 0; }
  echo "  [gen] $logtag -> $out (tp=$tp) $(ts)"; local pids=() nsh=$((8/tp)) sh
  for sh in $(seq 0 $((nsh-1))); do
    local devs=$(seq -s, $((sh*tp)) $((sh*tp+tp-1)))
    CUDA_VISIBLE_DEVICES=$devs $PY gen.py --model "$model" --data "$TRAIN" --n 1200 \
      --shard $sh/$nsh --seed $sh --max-new $MAXTOK --temperature $TEMP --tp $tp --gpu-mem 0.85 \
      "$@" --out "${out%.jsonl}.shard$sh.jsonl" > "logs/gen_${logtag}.shard$sh.log" 2>&1 & pids+=($!)
  done
  local rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
  [ $rc = 0 ] || { echo "  [gen] FAIL $logtag — see logs/gen_${logtag}.shard*.log"; return 1; }
  cat "${out%.jsonl}".shard*.jsonl > "$out"; rm -f "${out%.jsonl}".shard*.jsonl
  local n=$(wc -l <"$out"); [ "$n" -ge 1200 ] || { echo "  [gen] FAIL $logtag: only $n/1200"; return 1; }
  echo "  [gen] $logtag done: $n rows $(ts)"
}
push_trace(){ local traj="$1" leaf="$2" model="$3"
  $PY trace_stats.py --traj "$traj" --model "$model" --max-new $MAXTOK --out /tmp/tstats_olmo.json > /dev/null || return 1
  aws s3 cp "$traj" "$REG/traces/$leaf/traj.jsonl" --region $REGION --only-show-errors || return 1
  aws s3 cp /tmp/tstats_olmo.json "$REG/traces/$leaf/stats.json" --region $REGION --only-show-errors || return 1
  echo "  [trace] $leaf  $($PY -c "import json;s=json.load(open('/tmp/tstats_olmo.json'));print(f\"acc={s['answer_correct_pct']}% trunc={s['truncated_pct']}%\")")"
}
done_cell(){ aws s3 ls "$REG/checkpoint/$1/soft/seed${SEED:-1}/checkpoints/" --recursive --region $REGION 2>/dev/null | grep -q adapter_model; }

# ============================ STAGE 0: teacher privileged traces ============================
echo; echo "===== STAGE 0: OLMo teacher traces for '$PRIV' @ temp $TEMP, $MAXTOK tok $(ts) ====="
for T in $TEACHERS; do
  MT=$(mdl "$T"); TJ=$AB/teach_${T}_${PRIV}.jsonl
  gen8 "$MT" "$TJ" "teach_${T}_${PRIV}" "$(gtp "$T")" $GENFLAG || { echo "FAIL stage0 teacher $T" >> "$FAILLOG"; continue; }
  push_trace "$TJ" "model_quality/phi3_${T}_${PRIV}privilege" "$MT" || echo "FAIL trace-push teacher $T" >> "$FAILLOG"
done
[ -n "${GEN_ONLY:-}" ] && { echo "GEN_ONLY set -- STAGE 0 traces done, exiting before run_cell (serve the 32B, then re-run with OLMO_TEACHER_URL) $(ts)"; exit 0; }

# ============================ STAGE 2-5: train, eval, ingest, per cell ============================
run_cell(){ local T="$1" M="$2"
  local MT=$(mdl "$T"); local CELL=phi3_${STU}_seeing_${T}_${PRIV}_${M}; local TAG=phi3_${PRIV}_${M}_${T}
  if done_cell "$CELL"; then echo "===== [$CELL] already in registry, skip ====="; return 0; fi

  local OUT=$CKROOT/$TAG; local nck
  if [ -n "${RESUME:-}" ] && ls -d "$OUT"/checkpoint-* >/dev/null 2>&1; then
    # RESUME: checkpoints already trained on nvme -> SKIP training entirely (no served teacher required),
    # clear any stale/partial eval outputs, and fall through to the 8-GPU eval sweep below.
    nck=$(ls -d "$OUT"/checkpoint-* 2>/dev/null | wc -l)
    rm -f "$AB"/eval_${TAG}_*.jsonl results/eval_${TAG}_*.jsonl "$AB"/eval_${TAG}_*.json results/eval_${TAG}_*.json 2>/dev/null
    echo "===== [$CELL] RESUME: $nck existing ckpts on nvme -> SKIP train, straight to 8-GPU eval $(ts) ====="
  else
    # --- 32B teacher can't colocate (64GB) for EITHER method. soft-KL CD ALSO needs the teacher's LOGITS
    #     resident over the static trace (verified: 32b+sft OOM'd at ~76.5GB = 64GB teacher + 14GB student),
    #     not just OPCD's on-policy scoring. Require a SERVED teacher via OLMO_TEACHER_URL for ANY 32B method.
    #     Two-phase for 8-GPU-everything: (1) serve 32B on 4 cards + TRAIN_ONLY the student on the other 4,
    #     (2) kill the server and RESUME=1 (no URL) so the eval sweep gets all 8 GPUs. ---
    if [ "$T" = 32b ] && [ -z "$OLMO_TEACHER_URL" ]; then
      echo "!! [$CELL] 32B ($M) needs a SERVED teacher — soft-KL CD AND OPCD both load the teacher's logits."
      echo "!!   serve: CUDA_VISIBLE_DEVICES=4,5,6,7 $PY -m vllm.entrypoints.openai.api_server --model $(mdl 32b) --tensor-parallel-size 4 --gpu-memory-utilization 0.75 --max-model-len 20480 --port 8020"
      echo "!!   train: OLMO_TEACHER_URL=http://0.0.0.0:8020 TRAIN_ONLY=1 NPROC=4 TRAIN_GPUS=0,1,2,3 ICLR_TEACHERS=32b ICLR_METHODS=\"$M\" bash run_iclr_olmo.sh $PRIV"
      echo "!!   eval:  kill the server, then RESUME=1 ICLR_TEACHERS=32b ICLR_METHODS=\"$M\" bash run_iclr_olmo.sh $PRIV   (8-GPU sweep)"
      echo "SKIP $CELL (no OLMO_TEACHER_URL)" >> "$FAILLOG"; return 0
    fi
    rm -rf "$OUT"; rm -f "$AB"/eval_${TAG}_*.jsonl results/eval_${TAG}_*.jsonl \
          "$AB"/eval_${TAG}_*.json  results/eval_${TAG}_*.json  2>/dev/null
    local SRC=""      # off-policy static trace for sft; empty for opd (on-policy)
    case "$M" in
      sft)  SRC="--off-policy-static --static-traj $AB/teach_${T}_${PRIV}.jsonl";;
      opd)  SRC="";;
    esac
    if [ -n "$SRC" ]; then
      local sfile=$(echo "$SRC" | awk '{print $3}')
      [ -s "$sfile" ] || { echo "[$CELL] MISSING token source $sfile"; echo "FAIL $CELL (no token source)" >> "$FAILLOG"; return 1; }
    fi
    # cross-model teacher: served (32B via OLMO_TEACHER_URL, for ANY method — soft-KL CD needs the teacher
    # too) or colocated frozen local (7B fits on-card; 32B refused above without a URL).
    local XARG=""
    if [ "$T" != "$STU" ]; then
      if [ -n "$OLMO_TEACHER_URL" ]; then XARG="--teacher-url $OLMO_TEACHER_URL --teacher-model $MT"
      else XARG="--teacher-model-path $MT"; fi
    fi
    local TTEMP=""; [ "$PRIV" = base ] && [ "$T" = "$STU" ] && TTEMP="--teacher-temperature 1.0"  # degenerate base+self offset
    local GMEM=""; [ "$M" = opd ] && GMEM="--gpu-mem ${OPD_GMEM:-0.30}"  # opd colocates a mini(3.8B) rollout engine (~8GB weights + 8192-budget KV); 0.30 leaves room for the colocated frozen teacher (medium 14B ~28GB) + training on the same cards. Bump if "No available memory for cache blocks".

    echo; echo "===== [$CELL] train | teacher=$T($PRIV) method=$M ${TTEMP:+scorerT=1.0} ${GMEM:+$GMEM} $(ts) ====="
    CUDA_VISIBLE_DEVICES=$TRAIN_GPUS $ACC launch --config_file accelerate.yaml --num_processes $NPROC \
      --main_process_port 13496 \
      opsd_train.py --model "$MS" --data "$TRAIN" --no-gold-filter \
      $TRAINFLAG $SRC $XARG $TTEMP $GMEM \
      --bs 1 --grad-accum 1 --max-completion $MAXTOK --max-prompt 1536 --teacher-max-prompt 12288 \
      --jsd-clip off --beta 0.0 --temperature $TEMP --seed ${SEED:-1} \
      --lora-targets qkv_proj,o_proj,gate_up_proj,down_proj \
      --out "$OUT" --save-steps $SAVE --save-limit 20 --max-steps $STEPS \
      > "logs/${TAG}_train.log" 2>&1
    nck=$(ls -d "$OUT"/checkpoint-* 2>/dev/null | wc -l)
    echo "[$CELL] $nck checkpoints $(ts)"
    [ "$nck" -ge 1 ] || { echo "FAIL $CELL (0 checkpoints — see logs/${TAG}_train.log)" >> "$FAILLOG"; return 1; }
    [ -n "${TRAIN_ONLY:-}" ] && { echo "===== [$CELL] TRAIN_ONLY: $nck ckpts trained; STOP before eval. Kill the 32B server, then RESUME=1 bash run_iclr_olmo.sh $PRIV for the 8-GPU eval sweep $(ts) ====="; return 0; }
  fi

  echo "----- [$CELL] eval all ckpts: ProverQA-300 x $NS @ T=$TEMP $(ts) -----"
  local i=0
  for ck in $(ls -d "$OUT"/checkpoint-* 2>/dev/null | sort -t- -k2 -n); do
    [ -f "$ck/adapter_model.safetensors" ] || continue
    local st=$(basename "$ck" | sed 's/.*-//')
    CUDA_VISIBLE_DEVICES=${EVAL_ARR[$((i%NEVAL))]} $PY eval.py --model "$MS" --adapter "$ck" --data "$TEST" \
      --tag ${TAG}_s${st} --tp 1 --temperature $TEMP --n-samples $NS --max-new $MAXTOK --gpu-mem 0.9 \
      > "logs/eval_${TAG}_s${st}.log" 2>&1 & i=$((i+1)); [ $((i%NEVAL)) -eq 0 ] && wait
  done; wait
  mv results/eval_${TAG}_s*.jsonl results/eval_${TAG}_s*.json "$AB/" 2>/dev/null

  local PEAKSTEP=$($PY - "$TAG" "$AB" <<'PYEOF'
import json, glob, re, sys
tag, ab = sys.argv[1], sys.argv[2]
acc = {}
for f in glob.glob(f"{ab}/eval_{tag}_s*.json"):
    st = int(re.search(r'_s(\d+)\.json$', f).group(1)); acc[st] = json.load(open(f))["answer_correct_mean"]
print(max(acc, key=lambda s: acc[s]) if acc else "")
PYEOF
)
  [ -n "$PEAKSTEP" ] || { echo "FAIL $CELL (no eval summaries)" >> "$FAILLOG"; return 1; }
  echo "[$CELL] peak checkpoint = step $PEAKSTEP $(ts)"
  local PCK="$OUT/checkpoint-$PEAKSTEP"

  echo "----- [$CELL] peak-ckpt OOD (8-GPU sharded): ProofWriter-300 / ProntoQA-300 $(ts) -----"
  # Only 2 OOD datasets -> the old 1-GPU-each path wasted 6 cards. Shard EACH dataset across all $NEVAL
  # eval GPUs (~30 min/set) and merge (merge_eval_shards.py rebuilds the exact eval.py summary from the
  # per-row answer_correct; no re-scoring). per-shard VLLM_CACHE_ROOT + small stagger dodge the 8-way
  # compile-cache race on the p5 box.
  for spec in "pw:$PW" "pronto:$PRONTO"; do
    local nm=${spec%%:*} ds=${spec#*:}
    rm -f results/eval_${TAG}_${nm}.shard*.jsonl 2>/dev/null
    local pids=() k
    for k in $(seq 0 $((NEVAL-1))); do
      CUDA_VISIBLE_DEVICES=${EVAL_ARR[$k]} VLLM_CACHE_ROOT=/opt/dlami/nvme/vcache/${TAG}_${nm}_$k \
        $PY eval.py --model "$MS" --adapter "$PCK" --data "$ds" \
        --tag ${TAG}_${nm} --shard $k/$NEVAL --tp 1 --temperature $TEMP --n-samples $NS --max-new $MAXTOK --gpu-mem 0.9 \
        > "logs/eval_${TAG}_${nm}.shard$k.log" 2>&1 & pids+=($!); sleep 2
    done
    local rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
    [ $rc = 0 ] || echo "FAIL $CELL (OOD $nm shard eval — see logs/eval_${TAG}_${nm}.shard*.log)" >> "$FAILLOG"
    $PY merge_eval_shards.py --tag ${TAG}_${nm} --shards $NEVAL --n-samples $NS --temperature $TEMP --max-new $MAXTOK \
      > "logs/eval_${TAG}_${nm}.merge.log" 2>&1 || echo "FAIL $CELL (OOD $nm merge)" >> "$FAILLOG"
  done
  mv results/eval_${TAG}_pw.jsonl results/eval_${TAG}_pronto.jsonl "$AB/" 2>/dev/null
  mv results/eval_${TAG}_pw.json  results/eval_${TAG}_pronto.json  "$AB/" 2>/dev/null

  $PY build_iclr_stats.py --tag "$TAG" --dir "$AB" --cell "$CELL" --priv "$PRIV" \
      --teacher "$T" --method "$M" --peak-step "$PEAKSTEP" --out /tmp/stats_${TAG}.json || {
        echo "FAIL $CELL (stats build)" >> "$FAILLOG"; return 1; }
  local dst="$REG/checkpoint/$CELL/soft/seed${SEED:-1}"
  aws s3 cp /tmp/stats_${TAG}.json "$dst/stats.json" --region $REGION --only-show-errors
  aws s3 cp "$OUT/" "$dst/checkpoints/" --recursive --region $REGION \
    --exclude "*" --include "checkpoint-*/adapter_model.safetensors" --include "checkpoint-*/adapter_config.json" --only-show-errors
  for f in "$AB"/eval_${TAG}_s*.jsonl "$AB"/eval_${TAG}_pw.jsonl "$AB"/eval_${TAG}_pronto.jsonl; do
    [ -s "$f" ] && aws s3 cp "$f" "$dst/eval_rollouts/$(basename "$f")" --region $REGION --only-show-errors
  done
  local n_s3=$(aws s3 ls "$dst/checkpoints/" --recursive --region $REGION 2>/dev/null | grep -c adapter_model)
  echo "[$CELL] INGESTED: $n_s3 adapters on S3 (local $nck) $(ts)"
  $PY -c "import json;s=json.load(open('/tmp/stats_${TAG}.json'));m=s['metrics'];print(f\"  z3={m['z3_acc']} pw={m['pw_acc']} pronto={m['pronto_acc']} pass4={m['pass4']}\")"
  rm -rf "$OUT"
}

for T in $TEACHERS; do
  for M in $METHODS; do
    run_cell "$T" "$M" || echo "  [cell $T/$M returned nonzero]"
  done
done
echo; echo "############ OLMo RUN $PRIV COMPLETE $(ts) ############"
echo "=== FAILURES/SKIPS ==="; [ -s "$FAILLOG" ] && cat "$FAILLOG" || echo "  none"
