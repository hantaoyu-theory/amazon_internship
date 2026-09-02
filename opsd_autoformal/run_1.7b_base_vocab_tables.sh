#!/bin/bash
# Build the 1.7B-student BASE-author and VOCAB-author tables (analogs of inst2/inst3's 4B tables).
# 2 privileges x {4b,8b,14b,32b} authors x {sft, ladder, opd} columns, soft-KL (sft/ladder) + on-policy (opd).
# (author=1.7b self row skipped: 1.7b<-1.7b base/vocab self is degenerate; the 4-author cross rows are the table.)
# Each cell trains 400 steps + evals @8192, then INGESTS to qwen3_1.7b_seeing_<A>_<priv>_<col>/soft/seed1.
# C1 (author trace) reused from disk; C2 (base-after-seeing) captured as the ladder trace's own acc during gen.
# LARGE: ~24 training runs. Serial (each uses 8 GPUs). Resumable (skips cells already ingested).
set -u
cd "$(dirname "$0")"
export BARE_STMT=1 PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/hantaoyu/.venv/bin/python3
region=eu-south-1; REG=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_proverqa_newprompt/checkpoint
ts(){ date +%H:%M:%S; }

ingest(){ local tag="$1" box="$2"    # local ckpt tag -> registry box (soft/seed1)
  local OUT=/opt/dlami/nvme/ckpt_ladder/ckpt_${tag}; local dst="$REG/$box/soft/seed1"
  [ -d "$OUT" ] || { echo "  [ingest] no ckpt dir $OUT"; return 1; }
  $PY - "$tag" > /tmp/es_${tag}.json <<'PYEOF'
import json,glob,re,sys
tag=sys.argv[1]; acc={}
for f in glob.glob(f"results/ab_opsd/eval_{tag}_s*.jsonl"):
    st=int(re.search(r'_s(\d+)',f).group(1)); r=[json.loads(l) for l in open(f)]
    if len(r)>=300: acc[st]=round(100*sum(1 for x in r if x.get("answer_correct"))/len(r),1)
pk=max(acc.items(),key=lambda kv:kv[1]) if acc else (None,None)
print(json.dumps({"acc_per_step":{str(k):acc[k] for k in sorted(acc)},"peak":pk[1],"peak_step":pk[0],"seed":1,"temperature":0,"n_test":300},indent=1))
PYEOF
  aws s3 cp /tmp/es_${tag}.json "$dst/eval_scores.json" --region $region --only-show-errors
  aws s3 cp "$OUT/" "$dst/checkpoints/" --recursive --region $region \
    --exclude "*" --include "checkpoint-*/adapter_model.safetensors" --include "checkpoint-*/adapter_config.json" --only-show-errors
  echo "  [ingest] $box peak=$($PY -c "import json;print(json.load(open('/tmp/es_${tag}.json'))['peak'])") adapters=$(aws s3 ls $dst/checkpoints/ --recursive --region $region|grep -c adapter_model)"
}
done_cell(){ aws s3 ls "$REG/$1/soft/seed1/checkpoints/" --recursive --region $region 2>/dev/null | grep -q adapter_model; }

# run a cell up to 2x; if it still yields no registry ingest, LOG the failure (never silently drop)
FAILLOG=logs/tables_1.7b_bv.failures
: > $FAILLOG
for PRIV in base vocab; do
  RUN=run_softkl_cell_${PRIV}.sh
  for A in 1.7b 4b 8b 14b 32b; do
    echo "===== [$PRIV] author $A $(ts) ====="
    # sft + ladder (soft-KL) — one runner call produces BOTH direct & ladder cells
    if done_cell qwen3_1.7b_seeing_${A}_${PRIV}_sft && done_cell qwen3_1.7b_seeing_${A}_${PRIV}_ladder; then
      echo "  [$PRIV $A] sft+ladder already in registry, skip"
    else
      for attempt in 1 2; do
        bash $RUN 1.7b $A 1
        ingest softkl_direct_${A}${PRIV}_1.7b qwen3_1.7b_seeing_${A}_${PRIV}_sft
        ingest softkl_ladder_${A}${PRIV}_1.7b qwen3_1.7b_seeing_${A}_${PRIV}_ladder
        done_cell qwen3_1.7b_seeing_${A}_${PRIV}_sft && done_cell qwen3_1.7b_seeing_${A}_${PRIV}_ladder && break
        echo "  [$PRIV $A] sft/ladder attempt $attempt failed; $([ $attempt = 1 ] && echo retrying || echo GIVING UP)"
      done
      done_cell qwen3_1.7b_seeing_${A}_${PRIV}_sft || echo "FAIL $PRIV $A sft" >> $FAILLOG
      done_cell qwen3_1.7b_seeing_${A}_${PRIV}_ladder || echo "FAIL $PRIV $A ladder" >> $FAILLOG
    fi
    # opd (on-policy)
    if done_cell qwen3_1.7b_seeing_${A}_${PRIV}_opd; then echo "  [$PRIV $A] opd done, skip"; else
      for attempt in 1 2; do
        bash run_opd_priv.sh 1.7b $A $PRIV 1
        ingest opd_${PRIV}_1.7bstu_teacher${A} qwen3_1.7b_seeing_${A}_${PRIV}_opd
        done_cell qwen3_1.7b_seeing_${A}_${PRIV}_opd && break
        echo "  [$PRIV $A] opd attempt $attempt failed; $([ $attempt = 1 ] && echo retrying || echo GIVING UP)"
      done
      done_cell qwen3_1.7b_seeing_${A}_${PRIV}_opd || echo "FAIL $PRIV $A opd" >> $FAILLOG
    fi
  done
done
echo "=== FAILURES (need manual attention) ==="; cat $FAILLOG 2>/dev/null || echo "  none"
echo "TABLES_1.7B_BASE_VOCAB_DONE $(ts)"
