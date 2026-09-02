#!/usr/bin/env python3
# Resolve ProntoQA re-eval completion against shared S3, using the SAME freq-based naming as the scorer:
# a collided cell (name in both regs) -> eval_reeval16k_<kind>_<cell>.jsonl ; a unique cell -> plain name.
# Standalone (does its own aws s3 ls) so it can be called without a pipe/heredoc stdin conflict.
#   python3 reeval_resolve.py status                  -> "RESOLVED n/52" + "MISSING <kind:cell> ..."
#   python3 reeval_resolve.py collided-missing 0 3    -> kind_cell for this shard's collided cells absent on S3
import json, sys, subprocess, collections
REGION="eu-south-1"
ROLLS3="s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/reeval16k_pronto/roll"
mode = sys.argv[1] if len(sys.argv) > 1 else "status"
out = subprocess.run(["aws","s3","ls",ROLLS3+"/","--region",REGION],
                     capture_output=True, text=True).stdout
have = set(l.split()[-1] for l in out.splitlines() if l.strip() and l.split()[-1].endswith(".jsonl"))
full = json.load(open("results/reeval_manifest.json"))
FREQ = collections.Counter(x["cell"] for x in full)
def keyname(x): return f'{x["kind"]}_{x["cell"]}' if FREQ[x["cell"]] > 1 else x["cell"]
if mode == "collided-missing":
    coll = json.load(open("results/reeval_manifest_collided.json"))
    shard, n = int(sys.argv[2]), int(sys.argv[3])
    for i, x in enumerate(coll):
        if i % n != shard: continue
        k = f'{x["kind"]}_{x["cell"]}'
        if f'eval_reeval16k_{k}.jsonl' not in have: print(k)
else:
    miss = [f'{x["kind"]}:{x["cell"]}' for x in full
            if f'eval_reeval16k_{keyname(x)}.jsonl' not in have]
    print(f'RESOLVED {len(full)-len(miss)}/{len(full)}')
    print('MISSING ' + (' '.join(miss) if miss else 'none'))
