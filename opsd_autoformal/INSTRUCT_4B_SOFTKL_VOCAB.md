# inst3: SOFT-KL SFT for the 4B-student table, VOCAB-privilege authors (xB + vocab) — LOCAL-then-ingest

## What this is & why
Third point on the author-privilege spectrum for the 4B-student soft-KL table:
  gold (author trace ~95-97% correct) > **VOCAB (~78%)** > base (~61-74%).
VOCAB privilege = the author (and teacher) sees the gold FOL's PREDICATE SET only (which predicates exist),
NO structure/binding — it must recover the logical form itself. This fills the MID-quality region of the
(on-policyness × quality) surface, between inst1's gold table and inst2's base table. Together the three
sweep the privilege axis and let us map how the ladder benefit scales with author quality/gap.

8 cells = {direct, ladder} × authors {4b, 8b, 14b, 32b}, student = 4B:
- `softkl_direct_<A>vocab_4b` ← author-A VOCAB trace tokens             (registry column: sft)
- `softkl_ladder_<A>vocab_4b` ← 4B re-derivation seeing A's VOCAB ref    (registry column: ladder)
**TEACHER = frozen xB, conditioned on VOCAB (`--hint vocab`)** — predicate set, no gold structure.

## Registry destination (NEW _vocab_ sub-tree; does NOT touch gold or base cells)
`checkpoint/qwen3_4b_seeing_<A>_vocab_<col>/soft/seed<N>/`
inst3 = seed1 (1st uploader of the vocab sub-tree). SEED = sequential upload order; `"seed"` field == folder N.

## Step 0 — pull code (10 files; run_softkl_cell_vocab.sh is NEW)
```bash
cd ~/hantaoyu/opsd_autoformal
B=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal
for f in run_softkl_cell_vocab.sh opsd_train.py opsd_core/opsd_trainer.py opsd_core/proverqa_collator.py \
         gen.py eval.py train_common.py prompts_opsd_style.py accelerate.yaml accelerate_single.yaml; do
  aws s3 cp $B/$f $f --region eu-south-1
done
chmod +x run_softkl_cell_vocab.sh
```
CRITICAL: opsd_train.py must accept `--hint vocab` and `--seed`; opsd_trainer.py must be current (device_map for 32b). Re-pull if `--hint: invalid choice`.

## Step 1 — run the 4 pairs (each = gen vocab-author trace + gen ladder trace + 2×[8-GPU train + 8192 eval])
Runner AUTO-GENERATES `ladder_author_<A>_vocab.jsonl` (frozen xB + vocab, ~10 min/author) and the 4B ladder
trace if missing. (4b vocab author already exists at ~78%.) inst3 uses --seed 1:
```bash
cd ~/hantaoyu/opsd_autoformal
bash run_softkl_cell_vocab.sh 4b 4b  1 2>&1 | tee logs/softkl_vocab_4b_a4b.log
bash run_softkl_cell_vocab.sh 4b 8b  1 2>&1 | tee logs/softkl_vocab_4b_a8b.log
bash run_softkl_cell_vocab.sh 4b 14b 1 2>&1 | tee logs/softkl_vocab_4b_a14b.log
bash run_softkl_cell_vocab.sh 4b 32b 1 2>&1 | tee logs/softkl_vocab_4b_a32b.log   # LAST — device_map teacher, slow
```
Local tags: `softkl_{direct,ladder}_<A>vocab_4b`. SANITY: train log says `teacher=frozen <A> (--hint vocab,
no gold structure)`; vocab-author gen acc should be ~mid (roughly 78% for 4b, scaling with author) — NOT 95%
(gold) and NOT ~61% (base). If 95% or ~61%, wrong hint.

## Step 2 — report per-step z3 (LOCAL)
```bash
for A in 4b 8b 14b 32b; do for k in direct ladder; do tag=softkl_${k}_${A}vocab_4b
  echo "== $tag =="; for f in $(ls results/ab_opsd/eval_${tag}_s*.jsonl 2>/dev/null|sort -t s -k2 -n); do
    st=$(echo $f|grep -oE '_s[0-9]+'|grep -oE '[0-9]+')
    python3 -c "import json;r=[json.loads(l) for l in open('$f')];print('  s$st',round(100*sum(1 for x in r if x.get('answer_correct'))/len(r),1))"
  done; done; done
```

## Step 3 — ingest into the _vocab_ sub-tree, seed1
```bash
B=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_proverqa_newprompt/checkpoint
ORD=1
declare -A COL=( [direct]=sft [ladder]=ladder )
for A in 4b 8b 14b 32b; do for k in direct ladder; do
  tag=softkl_${k}_${A}vocab_4b
  dst="$B/qwen3_4b_seeing_${A}_vocab_${COL[$k]}/soft/seed${ORD}"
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
  "objective":"soft_kl","policy":"off_policy","author_mode":"vocab_privilege","teacher":"frozen_<A>_vocab",
  "seed":ordn,"temperature":0,"n_test":300},indent=1))
PY
  aws s3 cp /tmp/es.json "$dst/eval_scores.json" --region eu-south-1 --only-show-errors
  aws s3 cp /opt/dlami/nvme/ckpt_ladder/ckpt_${tag}/ "$dst/" --recursive --region eu-south-1 \
    --exclude "*" --include "checkpoint-*/adapter_model.safetensors" --include "checkpoint-*/adapter_config.json" --only-show-errors
  echo "$dst: $(aws s3 ls $dst/ --recursive --region eu-south-1|grep -c adapter_model) adapters"
done; done
# upload the vocab-author traces too (new data):
for A in 4b 8b 14b 32b; do
  aws s3 cp results/ab_opsd/ladder_author_${A}_vocab.jsonl \
    s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/results/ab_opsd/ladder_author_${A}_vocab.jsonl --region eu-south-1 --only-show-errors
done
```

## Failure modes
1. Stale opsd_train.py → `--hint: invalid choice: 'vocab'` or `--seed unrecognized`. Re-pull.
2. Verify teacher log says `--hint vocab, no gold structure` — not tier-3/gold, not opd/base.
3. vocab-author gen acc ~78%-ish (mid) — if 95% it's gold, if ~61% it's base → wrong hint / wrong runner.
4. 32b LAST: device_map teacher (auto), don't force 8-proc.
5. Write to `_vocab_` folders only — do NOT touch `_gold_` or `_base_` cells.
