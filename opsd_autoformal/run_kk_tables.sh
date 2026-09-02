#!/bin/bash
# Knights & Knaves cross-domain replication: student=1.7B, privileges {gold, base}, teachers {1.7b, 4b},
# methods {SFT, DPS(ladder), OPD}. 2 priv x 2 teacher x 3 method = 12 trained cells + C1/C2 gens.
# Mirrors the ProverQA table runners but with KK_TASK=1, KK data, 16384 budget, exact-match scoring.
#   C1 model-Q     = teacher-A + priv, gen on TEST (gold=sees solution/rationalizes; base=puzzle only)
#   C2 base-seeing = 1.7B base, ladder (sees A's trace), gen on TEST
#   SFT  = soft-KL off-policy on the author's privileged trace tokens
#   DPS  = soft-KL, student re-derives seeing author trace (ladder), teacher scores
#   OPD  = on-policy: student rolls out, frozen A+priv teacher scores
# Ingests peak z3(=exact-match acc) + adapters to a KK registry subtree.
set -u
cd "$(dirname "$0")"
export KK_TASK=1 PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NCCL_SOCKET_IFNAME=enp71s0 VLLM_DISABLE_CUSTOM_ALL_REDUCE=1 VLLM_ALLREDUCE_USE_SYMM_MEM=0
PY=/home/ubuntu/hantaoyu/.venv/bin/python3; ACC=/home/ubuntu/hantaoyu/.venv/bin/accelerate
region=eu-south-1; REG=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_kk_n5d4w3/checkpoint
TRAIN=data/kk_train.json; TEST=data/kk_test.json; AB=results/kk; mkdir -p "$AB" logs
MAXNEW=16384; MAXCOMP=6144   # KK n5d4w3 is verbose; gen/eval 16384, train completion 6144
ts(){ date +%H:%M:%S; }
mdl(){ case "$1" in 1.7b) echo Qwen/Qwen3-1.7B;; 4b) echo Qwen/Qwen3-4B;; 8b) echo Qwen/Qwen3-8B;;
                   14b) echo Qwen/Qwen3-14B;; 32b) echo Qwen/Qwen3-32B;; *) echo BAD;; esac; }
MS=Qwen/Qwen3-1.7B   # student fixed at 1.7B

# ---- helper: 8-way sharded gen ----
gen_data(){ local model="$1" data="$2" out="$3" priv="$4" auth="${5:-}"
  [ -s "$out" ] && [ "$(wc -l <$out)" -ge $(( $(wc -l <$data) - 30 )) ] && { echo "  [gen] $out exists"; return; }
  local flag=""; case "$priv" in gold) flag="--privileged";; base) flag="";; ladder) flag="--hint ladder --author-traj $auth";; esac
  local pids=()
  for i in $(seq 0 7); do
    CUDA_VISIBLE_DEVICES=$i $PY gen.py --model "$model" --data "$data" --n 100000 $flag --shard $i/8 \
      --max-new $MAXNEW --temperature 0.7 --tp 1 --gpu-mem 0.85 --out ${out%.jsonl}.sh$i.jsonl \
      > logs/$(basename ${out%.jsonl}).sh$i.log 2>&1 & pids+=($!)
  done; for p in "${pids[@]}"; do wait $p; done
  cat ${out%.jsonl}.sh*.jsonl > "$out"; rm -f ${out%.jsonl}.sh*.jsonl
  echo "  [gen] $out $(wc -l <$out) rows $(ts)"
}

ingest(){ local OUT="$1" box="$2"    # local ckpt dir -> registry box
  local dst="$REG/$box/soft/seed1"
  [ -d "$OUT" ] || { echo "  [ingest] no ckpt $OUT"; return 1; }
  $PY - "$OUT" > /tmp/kk_es.json <<'PYEOF'
import json,glob,re,sys,os
outdir=sys.argv[1]; tag=os.path.basename(outdir).replace("ckpt_","")
acc={}
for f in glob.glob(f"results/kk/eval_{tag}_s*.jsonl"):
    st=int(re.search(r'_s(\d+)',f).group(1)); r=[json.loads(l) for l in open(f)]
    if len(r)>=250: acc[st]=round(100*sum(1 for x in r if x.get("answer_correct"))/len(r),1)
pk=max(acc.items(),key=lambda kv:kv[1]) if acc else (None,None)
print(json.dumps({"acc_per_step":{str(k):acc[k] for k in sorted(acc)},"peak":pk[1],"peak_step":pk[0],"seed":1,"n_test":300,"metric":"kk_exact_match"},indent=1))
PYEOF
  aws s3 cp /tmp/kk_es.json "$dst/eval_scores.json" --region $region --only-show-errors
  aws s3 cp "$OUT/" "$dst/checkpoints/" --recursive --region $region \
    --exclude "*" --include "checkpoint-*/adapter_model.safetensors" --include "checkpoint-*/adapter_config.json" --only-show-errors
  echo "  [ingest] $box peak=$($PY -c "import json;print(json.load(open('/tmp/kk_es.json'))['peak'])")"
}
eval_ckpts(){ local OUT="$1" tag="$2"; local i=0
  for ck in $(ls -d $OUT/checkpoint-* 2>/dev/null|sort -t- -k2 -n); do
    [ -f "$ck/adapter_model.safetensors" ]||continue; st=$(basename $ck|sed 's/.*-//')
    CUDA_VISIBLE_DEVICES=$((i%8)) $PY eval.py --model "$MS" --adapter "$ck" --data "$TEST" --tag ${tag}_s${st} \
      --tp 1 --temperature 0 --max-new $MAXNEW --gpu-mem 0.9 > logs/eval_${tag}_s${st}.log 2>&1 & i=$((i+1)); [ $((i%8)) -eq 0 ] && wait
  done; wait
  mv results/eval_${tag}_s*.jsonl "$AB/" 2>/dev/null
}

# ================= main loop =================
AUTHORS="${KK_AUTHORS:-1.7b 4b}"   # override to run a subset on another box, e.g. KK_AUTHORS=8b
for PRIV in gold base; do
  for A in $AUTHORS; do
    MT=$(mdl $A); XARG=""; [ "$A" != 1.7b ] && XARG="--teacher-model-path $MT"
    echo "===== [KK $PRIV] teacher $A $(ts) ====="
    # ---- author trace (privileged teacher gen on TRAIN) : source for SFT tokens + ladder reference ----
    AUTH=$AB/kk_author_${A}_${PRIV}.jsonl
    gen_data "$MT" "$TRAIN" "$AUTH" "$PRIV"
    # ---- ladder trace: 1.7B re-derives on TRAIN seeing author trace (DPS token source) ----
    LAD=$AB/kk_ladder1.7b_${PRIV}_from${A}.jsonl
    gen_data "$MS" "$TRAIN" "$LAD" "ladder" "$AUTH"
    # ---- C1 (teacher on TEST) + C2 (1.7b base ladder on TEST), for the gen columns ----
    gen_data "$MT" "$TEST" "$AB/kk_c1_${A}_${PRIV}.jsonl" "$PRIV"
    gen_data "$MS" "$TEST" "$AB/kk_c2_${A}_${PRIV}.jsonl" "ladder" "$AB/kk_c1_${A}_${PRIV}.jsonl"

    HINT_TEACH="--hint opd"; [ "$PRIV" = gold ] && HINT_TEACH=""   # opd teacher: base=NL-only(opd); gold=tier3

    # ---- SFT (soft-KL off-policy static on AUTHOR trace tokens) ----
    TAG=kk_sft_${PRIV}_t${A}; OUT=/opt/dlami/nvme/ckpt_ladder/ckpt_${TAG}; rm -rf "$OUT"
    echo "  [SFT $PRIV t$A] $(ts)"
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 $ACC launch --config_file accelerate.yaml --num_processes 8 --main_process_port 13711 \
      opsd_train.py --model "$MS" --data "$TRAIN" --no-gold-filter --off-policy-static --static-traj "$AUTH" $HINT_TEACH $XARG \
      --vllm-mode colocate --gpu-mem 0.5 --bs 1 --grad-accum 1 --max-completion $MAXCOMP --max-prompt 2048 \
      --jsd-clip 1000000000 --beta 0.0 --temperature 1.1 --seed 1 \
      --lora-targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
      --out "$OUT" --save-steps 50 --save-limit 20 --max-steps 400 > logs/${TAG}_train.log 2>&1
    eval_ckpts "$OUT" "$TAG"; ingest "$OUT" qwen3_1.7b_seeing_${A}_${PRIV}_sft

    # ---- DPS (soft-KL off-policy static on LADDER trace = student re-derivation tokens) ----
    TAG=kk_dps_${PRIV}_t${A}; OUT=/opt/dlami/nvme/ckpt_ladder/ckpt_${TAG}; rm -rf "$OUT"
    echo "  [DPS $PRIV t$A] $(ts)"
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 $ACC launch --config_file accelerate.yaml --num_processes 8 --main_process_port 13712 \
      opsd_train.py --model "$MS" --data "$TRAIN" --no-gold-filter --off-policy-static --static-traj "$LAD" $HINT_TEACH $XARG \
      --vllm-mode colocate --gpu-mem 0.5 --bs 1 --grad-accum 1 --max-completion $MAXCOMP --max-prompt 2048 \
      --jsd-clip 1000000000 --beta 0.0 --temperature 1.1 --seed 1 \
      --lora-targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
      --out "$OUT" --save-steps 50 --save-limit 20 --max-steps 400 > logs/${TAG}_train.log 2>&1
    eval_ckpts "$OUT" "$TAG"; ingest "$OUT" qwen3_1.7b_seeing_${A}_${PRIV}_ladder

    # ---- OPD (on-policy: student rolls out, frozen A+priv scores) ----
    TAG=kk_opd_${PRIV}_t${A}; OUT=/opt/dlami/nvme/ckpt_ladder/ckpt_${TAG}; rm -rf "$OUT"
    GMEM=0.5; [ "$A" = 4b ] && GMEM=0.4; [ "$A" = 8b ] && GMEM=0.3   # 8b teacher colocate needs small vLLM frac
    echo "  [OPD $PRIV t$A] $(ts)"
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 $ACC launch --config_file accelerate.yaml --num_processes 8 --main_process_port 13713 \
      opsd_train.py --model "$MS" --data "$TRAIN" --no-gold-filter $HINT_TEACH $XARG \
      --vllm-mode colocate --gpu-mem $GMEM --bs 1 --grad-accum 1 --max-completion $MAXCOMP --max-prompt 2048 \
      --jsd-clip 1000000000 --beta 0.0 --temperature 1.1 --seed 1 \
      --lora-targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
      --out "$OUT" --save-steps 50 --save-limit 20 --max-steps 400 > logs/${TAG}_train.log 2>&1
    eval_ckpts "$OUT" "$TAG"; ingest "$OUT" qwen3_1.7b_seeing_${A}_${PRIV}_opd
  done
done
echo "KK_TABLES_DONE $(ts)"
