# inst2: SOFT-KL SFT — EXACT replicate of inst1's 1.7B table, DIFFERENT SEED — LOCAL-ONLY

## What this is
Reproduce inst1's soft-KL objective column for the **Model(1.7B) table**, as an independent **seed replicate**.
Same student (1.7B), same authors, same code, same everything — only the SEED differs. For each (1.7B, author)
cell you produce two soft-KL numbers, the objective-axis siblings of the hard-CE directsft & ladder cells:
- `softkl_direct_<A>_1.7b_seed<N>`  ← author-A gold tokens        (sibling of directsft)
- `softkl_ladder_<A>_1.7b_seed<N>`  ← 1.7B re-derivation seeing A  (sibling of ladder)

**Teacher = frozen Qwen3-<A> conditioned on GOLD (tier-3)** — the SAME teacher as OPSD(1.7b←A).
Only the trace TOKEN SOURCE differs between the two cells of a pair; teacher, gold FOL, KL (β=0 forward-KL),
lr 5e-6, temp 1.1, 400 steps are identical.

## SEED — the ONLY thing you change vs inst1
Pass a seed as the 3rd arg. **Use seed 1** (inst1 used seed 0 = the unsuffixed canonical run).
A different seed reseeds BOTH stochastic stages:
1. **ladder-trace generation** (temp 0.7 sampling) → you draw *different* re-derivation tokens (a real replicate),
2. **training** (dataloader shuffle order).
Eval is greedy (temp 0) → seed-independent, so eval adds no variance; the seed variance is entirely upstream.
Seeded runs auto-write `…_seed1` LOCAL tags (the runner suffixes by --seed), so local files never overwrite inst1's.
On INGEST (Step 3) these go to the registry's ordinal **seed2/** folder — you are the 2nd stored seed (inst1=seed1).
NOTE: the DIRECT token source (author gold trace) is a FIXED shared artifact and is NOT reseeded — that is
correct (it's the author model's own trace); the direct column's seed sensitivity is the training shuffle only.

## Your cells (Model(1.7B) table — IDENTICAL to inst1, seed 1)
- self : `run_softkl_cell.sh 1.7b 1.7b 1`
- 4B   : `run_softkl_cell.sh 1.7b 4b   1`
- 8B   : `run_softkl_cell.sh 1.7b 8b   1`
- 14B  : `run_softkl_cell.sh 1.7b 14b  1`
- 32B  : `run_softkl_cell.sh 1.7b 32b  1`   (auto device_map single-proc — slower; run LAST)

## Step 0 — pull code (9 files — opsd_trainer.py + runner are FRESH as of 2026-07-30; the S3 copy was stale before)
```bash
cd ~/hantaoyu/opsd_autoformal
B=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal
for f in run_softkl_cell.sh opsd_train.py opsd_core/opsd_trainer.py opsd_core/proverqa_collator.py \
         gen.py eval.py train_common.py accelerate.yaml accelerate_single.yaml; do
  aws s3 cp $B/$f $f --region eu-south-1
done
chmod +x run_softkl_cell.sh
```
CRITICAL: `opsd_trainer.py` MUST be from this pull (it now has the device_map cross-model teacher path AND
`opsd_train.py` now exposes `--seed`). If you hit `_get_frozen_teacher`/`TEACHER_DEVICE_MAP` errors or
`--seed: unrecognized`, you have the OLD code — re-pull.

## Step 0b — author gold traces (direct token source; shared; should already be present)
```bash
cd ~/hantaoyu/opsd_autoformal
for a in 4b 8b 14b 32b; do f=results/ab_opsd/ladder_author_${a}_gold.jsonl
  [ -s "$f" ] && echo "  OK $a $(wc -l <$f)" || echo "  MISSING ladder_author_${a}_gold.jsonl — pull from S3 (below)"; done
# if any missing:
#   aws s3 cp s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/results/ab_opsd/ladder_author_<a>_gold.jsonl \
#             results/ab_opsd/ --region eu-south-1
```
(For the self cell A=1.7b the direct source is the 1.7B gold trace `traj_bare_gold8192_17b.jsonl`; if you don't
have it, pull it the same way. The ladder trace is auto-generated per seed — no manual gen.)

## Step 1 — run the 5 cells (sequential; each = regen-ladder(seed1) + 2× [8-GPU train + 8192 greedy eval])
```bash
cd ~/hantaoyu/opsd_autoformal
bash run_softkl_cell.sh 1.7b 1.7b 1 2>&1 | tee logs/softkl_1.7b_a1.7b_s1.log
bash run_softkl_cell.sh 1.7b 4b   1 2>&1 | tee logs/softkl_1.7b_a4b_s1.log
bash run_softkl_cell.sh 1.7b 8b   1 2>&1 | tee logs/softkl_1.7b_a8b_s1.log
bash run_softkl_cell.sh 1.7b 14b  1 2>&1 | tee logs/softkl_1.7b_a14b_s1.log
bash run_softkl_cell.sh 1.7b 32b  1 2>&1 | tee logs/softkl_1.7b_a32b_s1.log   # LAST — device_map, slow
```
Tags: `softkl_direct_<A>_1.7b_seed1`, `softkl_ladder_<A>_1.7b_seed1`. Peaks printed at each cell's end.

### Sanity — is it running the CORRECT thing? (check these in the train log)
- Cross cells (A≠1.7b): log prints `FROZEN cross-model teacher: Qwen/Qwen3-<A>` (NOT 1.7B). Self prints self-teacher.
- inst1 seed-0 reference peaks to expect near (yours will differ by seed): direct 4b 66.7 / 8b 76.7 / 14b ~; ladder 4b 80.3 / 8b 78.3 / 14b ~.
  soft-direct ≈ the hard-CE directsft ref; soft-ladder is the one that jumps with a stronger teacher.

## Step 2 — report per-step z3 (LOCAL)
```bash
for A in 1.7b 4b 8b 14b 32b; do for k in direct ladder; do tag=softkl_${k}_${A}_1.7b_seed1
  echo "== $tag =="; for f in $(ls results/ab_opsd/eval_${tag}_s*.jsonl 2>/dev/null|sort -t s -k2 -n); do
    st=$(echo $f|grep -oE '_s[0-9]+'|grep -oE '[0-9]+')
    python3 -c "import json;r=[json.loads(l) for l in open('$f')];print('  s$st',round(100*sum(1 for x in r if x.get('answer_correct'))/len(r),1))"
  done; done; done
```

## Step 3 — ingest into the RESTRUCTURED registry, SEED2 (yours is the 2nd stored seed)
REGISTRY LAYOUT (post-restructure): `checkpoint/qwen3_1.7b_seeing_<A>_gold_<col>/<obj>/seed<N>/checkpoint-*`
  <col> ∈ {sft, ladder} (soft-KL direct→`sft`, soft-KL ladder→`ladder`); <obj>=soft ; <N> = ORDINAL seed folder.
CRITICAL: `seedN` is the Nth STORED seed, NOT the literal --seed. inst1's run is the 1st stored seed → lives
in seed1/ (its literal --seed was 0, so its eval_scores say "seed":0 inside seed1/ — that is CORRECT, not a
conflict). YOUR run is the 2nd stored seed (literal --seed 1) → write to **seed2/**. Do NOT touch seed1/.
```bash
B=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_proverqa_newprompt/checkpoint
# map soft-KL run "kind" (direct/ladder) -> registry column (sft/ladder)
declare -A COL=( [direct]=sft [ladder]=ladder )
for A in 1.7b 4b 8b 14b 32b; do for k in direct ladder; do
  tag=softkl_${k}_${A}_1.7b_seed1                       # your local tag (runner uses _seed1 suffix for --seed 1)
  dst="$B/qwen3_1.7b_seeing_${A}_gold_${COL[$k]}/soft/seed2"   # <-- SEED2, restructured path
  # SAFETY: refuse if seed2 already populated (don't clobber another run)
  if [ "$(aws s3 ls "$dst/" --recursive --region eu-south-1 2>/dev/null | grep -c adapter_model)" -gt 0 ]; then
    echo "SKIP $dst already has adapters — investigate before overwriting"; continue; fi
  python3 - "$tag" > /tmp/es.json <<'PY'
import json,glob,re,sys
tag=sys.argv[1]; acc={}
for f in glob.glob(f"results/ab_opsd/eval_{tag}_s*.jsonl"):
    st=int(re.search(r'_s(\d+)',f).group(1)); r=[json.loads(l) for l in open(f)]
    if len(r)>=300: acc[st]=round(100*sum(1 for x in r if x.get("answer_correct"))/len(r),1)
pk=max(acc.items(),key=lambda kv:kv[1])
print(json.dumps({"acc_per_step":{str(k):acc[k] for k in sorted(acc)},"peak":pk[1],"peak_step":pk[0],
  "objective":"soft_kl","policy":"off_policy","seed":1,"seed_ordinal":2,"temperature":0,"n_test":300},indent=1))
PY
  aws s3 cp /tmp/es.json "$dst/eval_scores.json" --region eu-south-1 --only-show-errors
  aws s3 cp /opt/dlami/nvme/ckpt_ladder/ckpt_${tag}/ "$dst/" --recursive --region eu-south-1 \
    --exclude "*" --include "checkpoint-*/adapter_model.safetensors" --include "checkpoint-*/adapter_config.json" --only-show-errors
  echo "$dst: $(aws s3 ls $dst/ --recursive --region eu-south-1|grep -c adapter_model) adapters"
done; done
```
NOTE: `eval_scores.json` stamps BOTH `"seed":1` (literal --seed you passed) and `"seed_ordinal":2` (which
seedN folder). That pair disambiguates forever — a reader never again mistakes "seed":0-in-seed1 for a bug.

## Common failure modes (what likely bit you last time)
1. **Stale `opsd_trainer.py` / `--seed unrecognized`** → re-pull Step 0. This was THE bug (S3 copy predated the fix).
2. **Hand-editing the runner** → DON'T. It takes `<student> <author> [seed]`. Never edit model paths inside it.
3. **Wrong teacher (1.7B everywhere)** → the runner sets teacher=frozen-<A> automatically via `--teacher-model-path`.
   Verify the log prints `FROZEN cross-model teacher: Qwen/Qwen3-<A>`. If it says 1.7B for an A≠1.7b cell, your args are wrong.
4. **Same seed as inst1** → then it's NOT an independent replicate (ladder tokens identical, only float noise differs). Use seed 1.
5. **32B author OOM in 8-proc** → A=32b auto-switches to device_map single-proc. Run it LAST; don't force 8-proc.
6. **BARE_STMT** — runner exports `BARE_STMT=1`; don't override. All traces/evals BARE+8192, eval greedy (temp 0).
