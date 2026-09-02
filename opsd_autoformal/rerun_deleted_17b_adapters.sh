#!/bin/bash
# Re-train (adapters ONLY, no eval) the 3 inst1-owned 1.7B hard-SFT boxes whose ckpt dirs were deleted in
# the disk cleanup. Eval rollouts + peaks already exist; we just need the adapters back for the registry.
# Uploads adapters to the matching qwen3_1.7b_seeing_<author>_<method> box.
set -e
cd "$(dirname "$0")"
export BARE_STMT=1 PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 NCCL_SOCKET_IFNAME=enp71s0
PY=/home/ubuntu/hantaoyu/.venv/bin/python3; ACC=/home/ubuntu/hantaoyu/.venv/bin/accelerate
M=Qwen/Qwen3-1.7B; TRAIN=data/proverqa_train.json; AB=results/ab_opsd
NR=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_proverqa_newprompt/checkpoint
ts(){ date +%H:%M:%S; }

# box  <-  trace
run(){ local box="$1" traj="$2" evaltag="$3"
  [ -s "$traj" ] || { echo "MISSING trace $traj"; return 1; }
  # write eval_scores.json from the box's SURVIVING eval rollouts (peaks already known)
  $PY - "$evaltag" "$box" > /tmp/rr_stats.json <<PYEOF
import json, glob, re, sys
tag, box = sys.argv[1], sys.argv[2]
acc={}
for f in glob.glob(f"results/ab_opsd/eval_{tag}_s*.jsonl"):
    st=int(re.search(r's(\d+)',f).group(1)); r=[json.loads(l) for l in open(f)]
    acc[st]=round(100*sum(1 for x in r if x.get("answer_correct"))/len(r),1)
peak=max(acc.items(),key=lambda kv:kv[1]) if acc else (None,None)
print(json.dumps({"acc_per_step":{str(k):acc[k] for k in sorted(acc)},"peak":peak[1],"peak_step":peak[0],"n_ckpts_uploaded":9,"source":"rerun_"+box},indent=1))
PYEOF
  aws s3 cp /tmp/rr_stats.json "$NR/$box/eval_scores.json" --region eu-south-1 --only-show-errors
  local OUT=/opt/dlami/nvme/ckpt_ladder/ckpt_rerun_${box}; rm -rf "$OUT"
  echo "[$box] train (adapters only) on $traj $(ts)"
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 $ACC launch --config_file accelerate.yaml --num_processes 8 --main_process_port 13501 \
    sft_train.py --model "$M" --traj "$traj" --no-gold-filter \
    --lr 5e-6 --bs 1 --grad-accum 1 --max-len 8704 --save-steps 50 --lora-r 64 --lora-alpha 128 \
    --lora-targets q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj --out "$OUT" > logs/rerun_${box}_train.log 2>&1
  local n=$(ls -d $OUT/checkpoint-* 2>/dev/null|wc -l); echo "[$box] $n ckpts $(ts)"
  aws s3 cp "$OUT/" "$NR/$box/checkpoints/" --recursive --region eu-south-1 \
    --exclude "*" --include "checkpoint-*/adapter_model.safetensors" --include "checkpoint-*/adapter_config.json" --only-show-errors
  echo "[$box] uploaded $(aws s3 ls $NR/$box/checkpoints/ --recursive --region eu-south-1 2>/dev/null|grep -c adapter_model) adapters"
}
run qwen3_1.7b_seeing_1.7b_directsft $AB/traj_bare_gold8192_17b.jsonl     hardsft_golddirect_17b
run qwen3_1.7b_seeing_4b_ladder      $AB/traj_bare_ladder4b_gold_17b.jsonl hardsft_ladder_17b
run qwen3_1.7b_seeing_4b_directsft   $AB/ladder_author_4b_gold.jsonl       hardsft_author4b_17b
echo "RERUN_17B_ADAPTERS_DONE $(ts)"
