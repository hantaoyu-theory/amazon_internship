#!/bin/bash
# Ingest completed BARE/8192 ladder+base work into the NEW registry prefix (old registry untouched).
#   registry/qwen3_proverqa_newprompt/
#     trace/<tracename>.jsonl                              <- 1200-train author/priv/base traces
#     checkpoint/<cell>/eval_rollouts/eval_<cell>_s*.jsonl <- 300-test per-ckpt eval rollouts
#     checkpoint/<cell>/eval_scores.json                  <- {acc_per_step, peak}
# Adapters (ckpts) live on NVMe and are disposable — NOT uploaded (eval rollouts are the durable result).
set -e
cd "$(dirname "$0")"
export PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH
PY=/home/ubuntu/hantaoyu/.venv/bin/python3
NR=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_proverqa_newprompt
AB=results/ab_opsd
S3(){ aws s3 cp "$1" "$2" --region eu-south-1 --only-show-errors; }

echo "=== [1/3] traces -> $NR/trace/ ==="
for f in $AB/ladder_author_*.jsonl $AB/traj_bare_*.jsonl $AB/base_train_*.jsonl; do
  [ -s "$f" ] || continue
  case "$f" in *.shard*.jsonl) continue;; esac   # skip partial in-flight shard files
  [ "$(wc -l <"$f")" -ge 1200 ] || { echo "  SKIP (incomplete, $(wc -l <"$f") rows): $(basename "$f")"; continue; }
  S3 "$f" "$NR/trace/$(basename "$f")" && echo "  trace: $(basename "$f")"
done

echo "=== [2/3] eval cells -> $NR/checkpoint/<cell>/ ==="
for tag in $(ls $AB/eval_hardsft_*_s*.jsonl 2>/dev/null | sed -E 's#.*/eval_(hardsft_[a-z0-9_]+)_s[0-9]+\.jsonl#\1#' | sort -u); do
  n=$(ls $AB/eval_${tag}_s*.jsonl 2>/dev/null | wc -l)
  [ "$n" -ge 1 ] || continue
  # compute eval_scores.json (acc per step + peak) locally, then upload rollouts + scores
  $PY - "$tag" "$AB" <<'PY'
import json, glob, re, sys, os
tag, ab = sys.argv[1], sys.argv[2]
acc={}
for f in glob.glob(f"{ab}/eval_{tag}_s*.jsonl"):
    st=int(re.search(r's(\d+)',f).group(1)); r=[json.loads(l) for l in open(f)]
    acc[st]=round(100*sum(1 for x in r if x.get("answer_correct"))/len(r),1)
peak=max(acc.items(), key=lambda kv: kv[1]) if acc else (None,None)
json.dump({"acc_per_step":{str(k):acc[k] for k in sorted(acc)}, "peak":peak[1], "peak_step":peak[0], "n_ckpts":len(acc)},
          open(f"{ab}/scores_{tag}.json","w"), indent=1)
print(f"  {tag}: peak {peak[1]} @s{peak[0]} ({len(acc)} ckpts)")
PY
  S3 "$AB/scores_${tag}.json" "$NR/checkpoint/${tag}/eval_scores.json"
  for f in $AB/eval_${tag}_s*.jsonl; do
    S3 "$f" "$NR/checkpoint/${tag}/eval_rollouts/$(basename "$f")"
  done
done

echo "=== [3/3] done. new-registry contents: ==="
aws s3 ls "$NR/" --recursive --region eu-south-1 2>/dev/null | awk '{n++} END{print "  "n" objects under qwen3_proverqa_newprompt/"}'
