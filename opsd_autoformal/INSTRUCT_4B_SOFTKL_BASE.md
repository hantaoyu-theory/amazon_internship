# inst2: SOFT-KL SFT for the 4B-student table, BASE authors (xB with NO gold reasoning) — LOCAL-then-ingest

## What this is & why
Reproduce the 4B soft-KL table, but rows = **xB BASE** (the frozen author's own capability, NO gold) instead
of "xB with gold reasoning". Motivation: with gold, every author trace is ~95-97% correct → the quality axis
is ceilinged and the student↔author distributional gap is tiny → all methods converged (~85, ladder benefit
vanished). BASE authors have GENUINE capability spread (acc rises ~4B 61 → 8B 67 → 14B 70 → 32B 74), so the
author-size axis becomes a real quality ladder, and the scaffold is now FALLIBLE (student re-derives seeing a
stronger-but-imperfect reference). Tests whether the ladder is capability-transfer (general) vs a gold trick.

8 cells = {direct, ladder} × authors {4b, 8b, 14b, 32b}, student = 4B. Two per (student,author) pair:
- `softkl_direct_<A>base_4b` ← author-A BASE trace tokens          (registry column: sft)
- `softkl_ladder_<A>base_4b` ← 4B re-derivation seeing A's BASE ref (registry column: ladder)

**TEACHER = frozen xB BASE, conditioned on BARE NL only (`--hint opd`, NO gold).** Pure capability ladder —
both the distilled tokens AND the teacher's context are gold-free. (Contrast the gold table: teacher saw gold.)

## Registry destination (NEW sub-tree, parallel to the gold table — does NOT touch gold cells)
`checkpoint/qwen3_4b_seeing_<A>_base_<col>/soft/seed<N>/`   ← note `_base_` (vs `_gold_` for the gold table).
inst2 = seed1 (1st uploader). SEED = sequential upload order, 1-indexed; `"seed"` field == folder number.

## Step 0 — pull code (10 files; run_softkl_cell_base.sh is NEW)
```bash
cd ~/hantaoyu/opsd_autoformal
B=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal
for f in run_softkl_cell_base.sh opsd_train.py opsd_core/opsd_trainer.py opsd_core/proverqa_collator.py \
         gen.py eval.py train_common.py prompts_opsd_style.py accelerate.yaml accelerate_single.yaml; do
  aws s3 cp $B/$f $f --region eu-south-1
done
chmod +x run_softkl_cell_base.sh
```
CRITICAL: this uses `--hint opd` (no-gold teacher). Confirm `opsd_train.py --hint` accepts `opd` (it does in
the synced version) and `opsd_trainer.py` is the current one (device_map path for 32b).

## Step 1 — run the 4 pairs (each = gen base-author trace + gen ladder trace + 2×[8-GPU train + 8192 eval])
The runner AUTO-GENERATES the base-author trace `traj_base_<A>.jsonl` (frozen xB base, bare NL, ~10 min/author)
and the 4B ladder trace, if missing. NO manual gen. inst2 uses --seed 1:
```bash
cd ~/hantaoyu/opsd_autoformal
bash run_softkl_cell_base.sh 4b 4b  1 2>&1 | tee logs/softkl_base_4b_a4b.log
bash run_softkl_cell_base.sh 4b 8b  1 2>&1 | tee logs/softkl_base_4b_a8b.log
bash run_softkl_cell_base.sh 4b 14b 1 2>&1 | tee logs/softkl_base_4b_a14b.log
bash run_softkl_cell_base.sh 4b 32b 1 2>&1 | tee logs/softkl_base_4b_a32b.log   # LAST — 32b gen needs tp2 + device_map teacher, slow
```
Local tags: `softkl_{direct,ladder}_<A>base_4b`. SANITY in the train log: it should say
`teacher=frozen <A> BASE (--hint opd, no gold)` — NOT tier-3/gold. And the base-author gen line prints the
author's z3 acc (expect ~61/67/70/74% for 4b/8b/14b/32b — MUCH lower than gold's 95-97%; that's the point).

## Step 2 — report per-step z3 (LOCAL)
```bash
for A in 4b 8b 14b 32b; do for k in direct ladder; do tag=softkl_${k}_${A}base_4b
  echo "== $tag =="; for f in $(ls results/ab_opsd/eval_${tag}_s*.jsonl 2>/dev/null|sort -t s -k2 -n); do
    st=$(echo $f|grep -oE '_s[0-9]+'|grep -oE '[0-9]+')
    python3 -c "import json;r=[json.loads(l) for l in open('$f')];print('  s$st',round(100*sum(1 for x in r if x.get('answer_correct'))/len(r),1))"
  done; done; done
```

## Step 3 — ingest into the _base_ sub-tree, seed1
```bash
B=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_proverqa_newprompt/checkpoint
ORD=1
declare -A COL=( [direct]=sft [ladder]=ladder )
for A in 4b 8b 14b 32b; do for k in direct ladder; do
  tag=softkl_${k}_${A}base_4b
  dst="$B/qwen3_4b_seeing_${A}_base_${COL[$k]}/soft/seed${ORD}"
  if [ "$(aws s3 ls "$dst/" --recursive --region eu-south-1 2>/dev/null | grep -c adapter_model)" -gt 0 ]; then
    echo "SKIP $dst populated"; continue; fi
  python3 - "$tag" "$ORD" > /tmp/es.json <<'PY'
import json,glob,re,sys
tag,ordn=sys.argv[1],int(sys.argv[2]); acc={}
for f in glob.glob(f"results/ab_opsd/eval_{tag}_s*.jsonl"):
    st=int(re.search(r'_s(\d+)',f).group(1)); r=[json.loads(l) for l in open(f)]
    if len(r)>=300: acc[st]=round(100*sum(1 for x in r if x.get("answer_correct"))/len(r),1)
pk=max(acc.items(),key=lambda kv:kv[1])
print(json.dumps({"acc_per_step":{str(k):acc[k] for k in sorted(acc)},"peak":pk[1],"peak_step":pk[0],
  "objective":"soft_kl","policy":"off_policy","author_mode":"base_no_gold","teacher":"frozen_<A>_base_opd",
  "seed":ordn,"temperature":0,"n_test":300},indent=1))
PY
  aws s3 cp /tmp/es.json "$dst/eval_scores.json" --region eu-south-1 --only-show-errors
  aws s3 cp /opt/dlami/nvme/ckpt_ladder/ckpt_${tag}/ "$dst/" --recursive --region eu-south-1 \
    --exclude "*" --include "checkpoint-*/adapter_model.safetensors" --include "checkpoint-*/adapter_config.json" --only-show-errors
  echo "$dst: $(aws s3 ls $dst/ --recursive --region eu-south-1|grep -c adapter_model) adapters"
done; done
```
ALSO upload the base-author + ladder TRACES (they're the new data, worth keeping):
```bash
for A in 4b 8b 14b 32b; do
  aws s3 cp results/ab_opsd/traj_base_${A}.jsonl \
    s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/results/ab_opsd/traj_base_${A}.jsonl --region eu-south-1 --only-show-errors
done
```

## Failure modes
1. Stale `opsd_train.py` → `--hint: invalid choice: 'opd'` or `--seed unrecognized`. Re-pull Step 0.
2. Verify teacher log says `<A> BASE (--hint opd, no gold)` — if it says tier-3/gold you pulled the wrong runner.
3. Base-author gen acc should be LOW (~60-74%), not 95%. If it's 95%, the author trace was gold-privileged by mistake (wrong runner).
4. 32b: author gen uses tp2, teacher uses device_map single-proc (auto). Run LAST, don't force 8-proc.
5. Write to `_base_` folders only — do NOT touch the `_gold_` cells.
