# inst2: OPSD gold (NEW OPSD-paper-style prompt) — 8b + 14b — A/B, LOCAL-ONLY

**Goal:** measure OPSD-gold under the new OPSD-paper-aligned prompt at 8b and 14b, to find where the
prompt effect crosses over. inst1 found: **1.7b OPSD gold +6.7 (new helps), 4b OPSD gold −3.6 (new hurts).**
Sign at 8b/14b is unknown — that's what these runs determine.

**References to compare against (current-prompt, canonical, z3 peak — verified on S3):**
- 8b OPSD gold  = **86.3** @s350
- 14b OPSD gold = **87.0** @s350   (already in the registry — do NOT re-run the baseline)

## Step 0 — pull the updated code (adds the OPSD_PROMPT_STYLE gate + prompts module)
```bash
cd ~/hantaoyu/opsd_autoformal
B=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal
for f in prompts_opsd_style.py gen.py eval.py opsd_core/proverqa_collator.py run_opsd_prompt_ab.sh; do
  aws s3 cp $B/$f $f --region eu-south-1
done
```
**Safety:** all edits are gated on `OPSD_PROMPT_STYLE=opsd`. With the env var UNSET, gen/eval/collator are
byte-identical to canonical (verified) — your normal runs are unaffected. The gate only activates for the
commands below.

## Step 1 — run 8b then 14b OPSD gold with the new prompt (LOCAL-ONLY, isolated folders)
`run_opsd_prompt_ab.sh` sets `OPSD_PROMPT_STYLE=opsd` internally, trains on-policy (colocate vLLM), evals on
the 300 test set, and writes EVERYTHING to `results/ab_opsd/` — **NO S3, NO registry ingest.** It will not
touch your canonical `checkpoint/qwen3_8b_proverqa_opsd_gold` cell.
```bash
cd ~/hantaoyu/opsd_autoformal
bash run_opsd_prompt_ab.sh opsd 8b  gold 2>&1 | tee logs/abopsd_8b_gold.log
bash run_opsd_prompt_ab.sh opsd 14b gold 2>&1 | tee logs/abopsd_14b_gold.log
```
(8b uses gpu-mem 0.45, 14b uses 0.40 for the colocate engine — already set in the runner. If 14b colocate
OOMs with `No available memory for the cache blocks`, tell agent1 — we may need `--vllm-tp`.)

## Step 2 — report back (do NOT upload; just send the peaks + per-step)
```bash
for tag in opsd_gold_8b opsd_gold_14b; do
  echo "== $tag =="
  for f in results/ab_opsd/eval_abopsd_${tag}_s*.jsonl; do
    st=$(echo $f|grep -oE '_s[0-9]+'|grep -oE '[0-9]+')
    python3 -c "import json;r=[json.loads(l) for l in open('$f')];print('  s$st',round(100*sum(1 for x in r if x.get('answer_correct'))/len(r),1))"
  done | sort -t s -k2 -n
done
```
Send agent1 the per-step z3 accuracy for both. We'll compute vampire + do the failure-mode read on inst1.

## Notes
- These are **analysis A/B runs** — keep them local (`results/ab_opsd/`). Do not ingest to the registry or
  push to S3; the canonical table stays as-is.
- 400 steps / save-50 / 8 ckpts / noclip (same recipe as the main sweep), so it's step-matched to the
  current-prompt cells for a clean comparison.
