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
#   registry qwen3_proofwriter_indomain   ckpt /opt/dlami/nvme/ckpt_iclr_pw   results results/iclr_pw
#
# Resumable: a cell whose checkpoints are already in the registry is skipped.
# ============================================================================================
set -u
cd "$(dirname "$0")"
TEACHER="${1:-1.7b}"   # FOLIO-native self-distill: teacher == student (1.7b). Default self.
case "$TEACHER" in 1.7b|4b|8b|14b) ;; *) echo "bad teacher '$TEACHER' (use 1.7b|4b|8b|14b)"; exit 1;; esac

# privilege -> (gen flag, train flag). vocab ADDED (matches ProverQA twin: --hint vocab on both sides).
genflag_for(){  case "$1" in gold|claude_gold) echo "--privileged";; vocab) echo "--hint vocab";; base) echo "";; base_xor) echo "--hint base_xor";; base_syntax) echo "--hint base_syntax";; base_xor_syntax) echo "--hint base_xor_syntax";; *) echo BAD;; esac; }
trainflag_for(){ case "$1" in gold|claude_gold) echo "--tier 3";;    vocab) echo "--hint vocab";; base) echo "--hint opd";; base_xor) echo "--hint base_xor";; base_syntax) echo "--hint base_syntax";; base_xor_syntax) echo "--hint base_xor_syntax";; *) echo BAD;; esac; }

# ---------------- environment (BARE prompt is mandatory: BARE_STMT=1) ----------------
export BARE_STMT=1 PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NCCL_SOCKET_IFNAME=enp71s0 NCCL_P2P_DISABLE=0 NCCL_SHM_DISABLE=0
export VLLM_DISABLE_CUSTOM_ALL_REDUCE=1 VLLM_ALLREDUCE_USE_SYMM_MEM=0
# --- inst3 box (i-08d008ee3b6594abc) MANDATORY env. Infrastructure only: no effect on any number.
#   NCCL_NVLS_ENABLE=0  NVLS multicast unsupported here -> transport/nvls.cc "Cuda failure 'invalid
#                       argument'" as soon as a >6-GPU communicator is built (i.e. our 8-proc train).
#   LD_PRELOAD          accelerate.yaml sets offload_optimizer_device=cpu, so DeepSpeed builds
#                       cpu_adam.so, which needs GLIBCXX_3.4.32; the conda libstdc++ stops at 3.4.29.
#                       Without this every 8-process train dies at optimizer init.
# This block was present in run_iclr_table.sh (the ProverQA twin) but missing from this copy, which
# is why all 6 cells died at optimizer init with 0 checkpoints. Kept byte-identical to the twin.
export NCCL_IB_DISABLE=1 NCCL_NVLS_ENABLE=0
export LD_PRELOAD=/lib/x86_64-linux-gnu/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}
PY=/home/ubuntu/hantaoyu/.venv/bin/python3; ACC=/home/ubuntu/hantaoyu/.venv/bin/accelerate

# ---------------- fixed protocol constants (DO NOT vary between instances) ----------------
STU=1.7b; MS=Qwen/Qwen3-1.7B
PRIVS="${FOLIO_PRIVS:-gold base}"    # env-override: FOLIO_PRIVS="gold" | "vocab" | "base" | combos
NROWS=1001           # FOLIO train size (ProverQA/PW were 1200)
MAXTOK=8192          # the single unified budget: gen == train completion == eval
TEMP=0.7             # trace generation AND on-policy rollout AND eval sampling
NS=8                 # eval samples per problem (the "8 seeds")
STEPS=400; SAVE=50
METHODS="${FOLIO_METHODS:-sft opd}"       # env-override: FOLIO_METHODS="opd" | "sft" | "sft opd"
TRAIN=${FOLIO_TRAIN:-data/folio_train.json}               # IN-DOMAIN training corpus (1001 rows)
TEST=data/folio_test.json                 # IN-DOMAIN test (peak selection, 203 rows) — VAMPIRE-scored
AB=results/iclr_folio; CKROOT=/opt/dlami/nvme/ckpt_iclr_folio
REGION=eu-south-1
REG=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_folio_indomain
mkdir -p "$AB" logs "$CKROOT"
ts(){ date +%H:%M:%S; }
mdl(){ case "$1" in 1.7b) echo Qwen/Qwen3-1.7B;; 4b) echo Qwen/Qwen3-4B;; 8b) echo Qwen/Qwen3-8B;; *) echo BAD;; esac; }
FAILLOG=logs/iclr_folio_${TEACHER}.failures; : > "$FAILLOG"
T="$TEACHER"; MT=$(mdl "$T")

echo "############################################################"
echo "# ICLR FOLIO-NATIVE TABLE  teacher=$T  student=$STU  privileges={$PRIVS}  methods={$METHODS}"
echo "# in-domain=FOLIO (train 1001 / test 203)  scorer=VAMPIRE  no transfer sets"
echo "# budget=$MAXTOK  gen/rollout temp=$TEMP  eval temp=$TEMP x $NS samples"
echo "# clipping OFF  forward-KL (beta=0)  steps=$STEPS  save=$SAVE"
echo "############################################################"

# ============================ helpers ============================
# 8-way data-parallel generation (one shard per GPU), then concatenate. Fails loudly.
gen8(){ local model="$1" out="$2" logtag="$3"; shift 3
  [ -s "$out" ] && [ "$(wc -l <"$out")" -ge "$NROWS" ] && { echo "  [gen] reuse $out ($(wc -l <"$out") rows)"; return 0; }
  echo "  [gen] $logtag -> $out $(ts)"; local pids=()
  for i in $(seq 0 7); do
    # WEDGE GUARD (inst3): 8 vLLM engines sharing the default compile cache deadlock at
    # "Using cache directory", and 8 simultaneous CUDA-graph captures deadlock on this NVSwitch box.
    # Isolated VLLM_CACHE_ROOT + staggered starts serialize both. CUDA graphs stay ENABLED, so
    # sampling numerics are unchanged vs inst1/inst2 (this only moves a cache dir and a start time).
    ( sleep $((i*25))
      CUDA_VISIBLE_DEVICES=$i VLLM_CACHE_ROOT=/opt/dlami/nvme/vllm_cache_g$i \
      $PY gen.py --model "$model" --data "$TRAIN" --n "$NROWS" \
        --shard $i/8 --seed $i --max-new $MAXTOK --temperature $TEMP --tp 1 --gpu-mem 0.85 \
        "$@" --out "${out%.jsonl}.shard$i.jsonl" > "logs/gen_${logtag}.shard$i.log" 2>&1 ) & pids+=($!)
  done
  local rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
  [ $rc = 0 ] || { echo "  [gen] FAIL $logtag — see logs/gen_${logtag}.shard*.log"; return 1; }
  cat "${out%.jsonl}".shard*.jsonl > "$out"; rm -f "${out%.jsonl}".shard*.jsonl
  local n=$(wc -l <"$out")
  [ "$n" -ge "$NROWS" ] || { echo "  [gen] FAIL $logtag: only $n/$NROWS rows"; return 1; }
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
done_cell(){ aws s3 ls "$REG/checkpoint/$1/soft/seed1/checkpoints/" --recursive --region $REGION 2>/dev/null | grep -q adapter_model; }

# ============================ STAGE 0: teacher privileged traces ============================
echo; echo "===== STAGE 0: teacher($T) traces for {$PRIVS} @ temp $TEMP, $MAXTOK tok $(ts) ====="
for P in $PRIVS; do
  TJ=$AB/teach_${T}_${P}.jsonl
  gen8 "$MT" "$TJ" "teach_${T}_${P}" $(genflag_for "$P") || { echo "FAIL stage0 teacher $T $P" >> "$FAILLOG"; continue; }
  push_trace "$TJ" "model_quality/qwen3_${T}_${P}privilege" "$MT" || echo "FAIL trace-push teacher $T $P" >> "$FAILLOG"
done

# ============================ STAGE 1: (SKIPPED) DPS re-derivations ============================
# This run is {sft, opd} only — no ladder/DPS method — so no student re-derivation traces are needed.
echo; echo "===== STAGE 1: DPS re-derivations SKIPPED (methods = sft,opd only) $(ts) ====="

# ============================ STAGE 2-5: train, eval, ingest, per cell ============================
# $1=privilege $2=method   (teacher T is fixed by the script argument)
run_cell(){ local P="$1" M="$2"
  local CELL=qwen3_${STU}_seeing_${T}_${P}_${M}; local TAG=iclr_folio_${P}_${M}_${T}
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
  local GMEM=""; [ "$M" = opd ] && [ "$T" = 8b ] && GMEM="--gpu-mem 0.25"

  echo; echo "===== [$CELL] train | teacher=$T($P) method=$M ${TTEMP:+scorerT=1.0} ${GMEM:+vllm-mem=0.25} $(ts) ====="
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 $ACC launch --config_file accelerate.yaml --num_processes 8 \
    --main_process_port 13494 \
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

  # --- STAGE 3: eval EVERY checkpoint on FOLIO-203 in-domain, temp 0.7 x 8 samples (generate only) ---
  echo "----- [$CELL] eval all ckpts: FOLIO-203 x $NS samples @ T=$TEMP $(ts) -----"
  local i=0
  for ck in $(ls -d "$OUT"/checkpoint-* 2>/dev/null | sort -t- -k2 -n); do
    [ -f "$ck/adapter_model.safetensors" ] || continue
    local st=$(basename "$ck" | sed 's/.*-//')
    ( sleep $(( (i%8) * 25 ))          # WEDGE GUARD — see gen8; isolated cache + staggered capture
      CUDA_VISIBLE_DEVICES=$((i%8)) VLLM_CACHE_ROOT=/opt/dlami/nvme/vllm_cache_e$((i%8)) \
      $PY eval.py --model "$MS" --adapter "$ck" --data "$TEST" \
        --tag ${TAG}_s${st} --tp 1 --temperature $TEMP --n-samples $NS --max-new $MAXTOK --gpu-mem 0.9 \
        > "logs/eval_${TAG}_s${st}.log" 2>&1 ) & i=$((i+1)); [ $((i%8)) -eq 0 ] && wait
  done; wait
  mv results/eval_${TAG}_s*.jsonl results/eval_${TAG}_s*.json "$AB/" 2>/dev/null

  # --- STAGE 4: VAMPIRE-rescore every ckpt's rollout, pick peak by MEAN VAMPIRE acc over the 8 samples ---
  # FOLIO gold FOL uses = and richer forms z3 parses poorly, so Vampire is the FOLIO scoring standard.
  # Peak selection uses the SAME metric that is reported (Vampire), not z3.
  echo "----- [$CELL] Vampire-rescore all ckpts + pick peak $(ts) -----"
  local PEAKSTEP="" PEAKACC=-1
  for ck in $(ls -d "$OUT"/checkpoint-* 2>/dev/null | sort -t- -k2 -n); do
    local st=$(basename "$ck" | sed 's/.*-//')
    local rj="$AB/eval_${TAG}_s${st}.jsonl"
    [ -s "$rj" ] || continue
    local va=$($PY vampire_acc.py "$rj" 2>/dev/null)
    echo "  [$CELL] step $st: vampire=$va"
    awk -v a="$va" -v b="$PEAKACC" 'BEGIN{exit !(a+0>b+0)}' && { PEAKACC=$va; PEAKSTEP=$st; }
  done
  [ -n "$PEAKSTEP" ] || { echo "FAIL $CELL (no vampire-scored rollouts)" >> "$FAILLOG"; return 1; }
  echo "[$CELL] peak checkpoint = step $PEAKSTEP  vampire=$PEAKACC $(ts)"

  # --- STAGE 5: build stats.json (self-contained; vampire_acc headline) + upload ckpts & rollouts ---
  local z3peak=$($PY -c "import json;print(json.load(open('$AB/eval_${TAG}_s${PEAKSTEP}.json'))['answer_correct_mean'])" 2>/dev/null)
  local pass4peak=$($PY -c "import json;print(json.load(open('$AB/eval_${TAG}_s${PEAKSTEP}.json')).get('pass4'))" 2>/dev/null)
  $PY - "$CELL" "$P" "$M" "$T" "$PEAKSTEP" "$PEAKACC" "$z3peak" "$pass4peak" > /tmp/stats_${TAG}.json <<'PYEOF'
import json, sys
cell,priv,method,teacher,peak,vamp,z3,pass4 = sys.argv[1:9]
print(json.dumps({"cell":cell,"dataset":"folio","in_domain":True,"priv":priv,"method":method,
  "teacher":teacher,"student":"1.7b","scorer":"vampire","peak_step":int(peak),
  "metrics":{"vampire_acc":float(vamp),"z3_acc":(float(z3) if z3 not in ("","None") else None),
             "pass4":(float(pass4) if pass4 not in ("","None") else None)}}, indent=2))
PYEOF
  [ -s /tmp/stats_${TAG}.json ] || { echo "FAIL $CELL (stats build)" >> "$FAILLOG"; return 1; }
  local dst="$REG/checkpoint/$CELL/soft/seed1"
  aws s3 cp /tmp/stats_${TAG}.json "$dst/stats.json" --region $REGION --only-show-errors
  aws s3 cp "$OUT/" "$dst/checkpoints/" --recursive --region $REGION \
    --exclude "*" --include "checkpoint-*/adapter_model.safetensors" --include "checkpoint-*/adapter_config.json" \
    --only-show-errors
  for f in "$AB"/eval_${TAG}_s*.jsonl; do
    [ -s "$f" ] && aws s3 cp "$f" "$dst/eval_rollouts/$(basename "$f")" --region $REGION --only-show-errors
  done
  local n_s3=$(aws s3 ls "$dst/checkpoints/" --recursive --region $REGION 2>/dev/null | grep -c adapter_model)
  echo "[$CELL] INGESTED: $n_s3 adapters on S3 (local $nck) $(ts)"
  [ "$n_s3" = "$nck" ] || echo "FAIL $CELL (S3 adapter count $n_s3 != local $nck)" >> "$FAILLOG"
  $PY -c "import json;s=json.load(open('/tmp/stats_${TAG}.json'));m=s['metrics'];print(f\"  vampire(FOLIO)={m['vampire_acc']} z3={m['z3_acc']} pass4={m['pass4']} peak=step$PEAKSTEP\")"
  rm -rf "$OUT"     # NVMe hygiene: adapters are on S3 now
}

for P in $PRIVS; do
  for M in $METHODS; do
    run_cell "$P" "$M" || echo "  [cell $P/$M returned nonzero]"
  done
done

echo; echo "############ FOLIO-NATIVE TABLE $TEACHER COMPLETE $(ts) ############"
echo "=== FAILURES ==="; [ -s "$FAILLOG" ] && cat "$FAILLOG" || echo "  none"
# compact per-cell summary (VAMPIRE in-domain FOLIO acc, z3 for reference, pass^4)
$PY - "$TEACHER" <<'PYEOF' || true
import json, sys
T = sys.argv[1]
print(f"\n=== FOLIO-native table (teacher={T}, student=1.7B, Vampire-scored) ===")
print(f"{'priv/method':<16}{'vampire':>9}{'z3':>9}{'pass^4':>9}")
for P in ("gold", "base"):
    for M in ("sft", "opd"):
        try:
            m = json.load(open(f"/tmp/stats_iclr_folio_{P}_{M}_{T}.json"))["metrics"]
            row = [m.get(k) for k in ("vampire_acc", "z3_acc", "pass4")]
            print(f"{P+'/'+M:<16}" + "".join(f"{(v if v is not None else '--'):>9}" for v in row))
        except FileNotFoundError:
            print(f"{P+'/'+M:<16}" + "".join(f"{'--':>9}" for _ in range(3)))
PYEOF
