#!/bin/bash
# INST3: fill the two undertrained 32B-gold-OPD cells with proper ga1/400 runs, then ingest to registry.
# Cells:  qwen3_1.7b_seeing_32b_gold_opd  and  qwen3_4b_seeing_32b_gold_opd  (soft/seed1)
# Each is a 32B-teacher OPSD run: single process, teacher sharded via device_map across all 8 GPUs,
# student (1.7b then 4b) trains in-process; colocate vLLM at gpu-mem 0.25. Uses the PROVEN v2 runner.
#   Usage: ./run_32b_gold_opd_inst3.sh              # both students, serial (1.7b then 4b)
#          ./run_32b_gold_opd_inst3.sh 4b           # just one
set -u
cd "$(dirname "$0")"
export PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
PY=/home/ubuntu/hantaoyu/.venv/bin/python3
region=eu-south-1; REG=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_proverqa_newprompt/checkpoint
ts(){ date +%H:%M:%S; }
STUDENTS="${1:-1.7b 4b}"

ingest(){ local S="$1"
  local TAG=opsd_${S}stu_gold_teacher32b
  local OUT=/opt/dlami/nvme/ckpt_ladder/ckpt_${TAG}
  local box=qwen3_${S}_seeing_32b_gold_opd
  local dst="$REG/$box/soft/seed1"
  [ -d "$OUT" ] || { echo "  [ingest $S] no ckpt dir $OUT — training failed?"; return 1; }
  # build eval_scores.json from the per-step evals (peak = highest answer_correct over >=300-row evals)
  $PY - "$TAG" > /tmp/es_${TAG}.json <<'PYEOF'
import json,glob,re,sys
tag=sys.argv[1]; acc={}
for f in glob.glob(f"results/ab_opsd/eval_{tag}_s*.jsonl"):
    st=int(re.search(r'_s(\d+)',f).group(1)); r=[json.loads(l) for l in open(f)]
    if len(r)>=300: acc[st]=round(100*sum(1 for x in r if x.get("answer_correct"))/len(r),1)
pk=max(acc.items(),key=lambda kv:kv[1]) if acc else (None,None)
print(json.dumps({"acc_per_step":{str(k):acc[k] for k in sorted(acc)},"peak":pk[1],"peak_step":pk[0],
 "objective":"soft_kl","policy":"on_policy_opsd","teacher":"frozen_32b+gold_tier3",
 "seed":1,"temperature":0,"n_test":300,"note":"ga1/400 proper run (replaces deleted 150-step undertrained)"},indent=1))
PYEOF
  # wipe any stale content, then upload eval_scores + adapters
  aws s3 rm "$dst/" --recursive --region $region --only-show-errors 2>/dev/null
  aws s3 cp /tmp/es_${TAG}.json "$dst/eval_scores.json" --region $region --only-show-errors
  aws s3 cp "$OUT/" "$dst/checkpoints/" --recursive --region $region \
    --exclude "*" --include "checkpoint-*/adapter_model.safetensors" --include "checkpoint-*/adapter_config.json" --only-show-errors
  local nad=$(aws s3 ls "$dst/checkpoints/" --recursive --region $region 2>/dev/null | grep -c adapter_model)
  echo "  [ingest $S] $box peak=$($PY -c "import json;print(json.load(open('/tmp/es_${TAG}.json'))['peak'])") adapters=$nad $(ts)"
}

done_cell(){ aws s3 ls "$REG/qwen3_${1}_seeing_32b_gold_opd/soft/seed1/checkpoints/" --recursive --region $region 2>/dev/null | grep -q adapter_model; }

: > logs/inst3_32b_gold_opd.failures
for S in $STUDENTS; do
  echo "===== [inst3] 32B-gold-OPD student=$S $(ts) ====="
  if done_cell "$S"; then echo "  [$S] already in registry (adapters present) — skip"; continue; fi
  for attempt in 1 2; do
    bash run_opsd_32bteacher_v2.sh "$S"          # trains ga1/400 + evals all ckpts (device_map teacher)
    ingest "$S"
    done_cell "$S" && break
    echo "  [$S] attempt $attempt produced no adapters; $([ $attempt = 1 ] && echo retrying || echo GIVING UP) $(ts)"
  done
  done_cell "$S" || echo "FAIL 32b_gold_opd $S" >> logs/inst3_32b_gold_opd.failures
done
echo "=== FAILURES ==="; cat logs/inst3_32b_gold_opd.failures 2>/dev/null | grep -v '^$' || echo "  none"
echo "INST3_32B_GOLD_OPD_DONE $(ts)"
