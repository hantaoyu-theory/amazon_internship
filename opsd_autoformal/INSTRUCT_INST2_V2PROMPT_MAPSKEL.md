# inst2: v2-prompt sSFT — 1.7b MAPPING + SKELETON — A/B, LOCAL-ONLY

**Goal:** measure 1.7b soft-SFT under the **v2 prompt** for the `mapping` and `skeleton` privileges.
inst1 is running `gold` on the same prompt in parallel. These three fill the v2 gold/mapping/skeleton
row so we can compare against the current-prompt row (gold 65.0, mapping 63.3, skeleton TBD).

## What changed in the v2 prompt (why we're re-running)
The privileged/eval prompt was vague and **self-contradictory** — it told the model "do NOT decide
truth, just translate" while feeding a question that literally asked "is the following statement true,
false, or uncertain?". Every trace went into solve-mode (modus ponens) instead of translate-mode, and
gold even dropped the negation on the conclusion. v2 fixes this:
- **Question line** is now the **bare statement** ("Paloma does not proudly represent her culture.") —
  the "is it true/false/uncertain?" framing is stripped.
- The spec **drops** the "Do NOT decide truth ... just translate" clause.
- gold/skeleton/mapping refs use a "for your reference" label (no code-fences around gold).
All gated on `OPSD_PROMPT_STYLE=opsd`; with the var UNSET, everything is byte-identical to canonical.

## Step 0 — pull the updated code (6 files)
```bash
cd ~/hantaoyu/opsd_autoformal
B=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal
for f in prompts_opsd_style.py gen.py eval.py opsd_core/proverqa_collator.py opsd_train.py run_opsd_prompt_ab.sh; do
  aws s3 cp $B/$f $f --region eu-south-1
done
```
**NOTE (fix 2026-07-28):** `opsd_train.py` MUST be in the pull list — the previous list omitted it, so
`--hint mapping` was rejected by its argparse `choices` (collator/gen supported mapping but the trainer
didn't). The S3 `opsd_train.py` now includes `mapping` in `--hint` choices. If you already pulled the
5-file list and mapping failed with `invalid choice: 'mapping'`, just re-pull `opsd_train.py` and re-run
`sft 1.7b mapping` (the trace regenerates automatically).

## Step 1 — run 1.7b sSFT mapping then skeleton (LOCAL-ONLY, v2 prompt)
`run_opsd_prompt_ab.sh` sets `OPSD_PROMPT_STYLE=opsd` internally, **regenerates** a fresh v2 privileged
trace (1200 rows, base-1.7B + hint), soft-SFT trains on it (off-policy, static, tier 3, --no-gold-filter,
noclip, 400 steps / save-50 / 8 ckpts), evals all 8 ckpts on the 300-test, writes EVERYTHING to
`results/ab_opsd/` under **v2-tagged names** — **NO S3, NO registry, NO ingest.**
```bash
cd ~/hantaoyu/opsd_autoformal
bash run_opsd_prompt_ab.sh sft 1.7b mapping  2>&1 | tee logs/abopsd_v2_sft_mapping_17b.log
bash run_opsd_prompt_ab.sh sft 1.7b skeleton 2>&1 | tee logs/abopsd_v2_sft_skeleton_17b.log
```
(1.7b, gpu-mem 0.5 — already set. Trace regen is ~5 min, train ~35 min, eval ~10 min per privilege.)

## Step 2 — report back (do NOT upload; just send peaks + per-step)
```bash
for tag in abopsd_v2_sft_mapping_17b abopsd_v2_sft_skeleton_17b; do
  echo "== $tag =="
  for f in results/ab_opsd/eval_${tag}_s*.jsonl; do
    st=$(echo $f|grep -oE '_s[0-9]+'|grep -oE '[0-9]+')
    python3 -c "import json;r=[json.loads(l) for l in open('$f')];print('  s$st',round(100*sum(1 for x in r if x.get('answer_correct'))/len(r),1))"
  done | sort -t s -k2 -n
done
```
Send agent1 the per-step z3 accuracy for both. We compute vampire + failure-mode read on inst1.

## Refs to compare against (current prompt, 1.7b sSFT, z3 peak)
- gold = 65.0, mapping = 63.3 (skeleton current-prompt peak = TBD, ask agent1 if needed).
- inst1 also measured the priv-base ceiling under the OLD prompt (base+gold-hint 66.3, base+mapping-hint
  63.7). If you have a spare few minutes, a v2 priv-base eval is a fast ceiling proxy — but the sSFT runs
  are the priority; do those first.

## Notes / guardrails
- **LOCAL-ONLY.** Everything stays in `results/ab_opsd/` with the `abopsd_v2_` prefix. Do NOT ingest to
  the registry or push to S3 — the canonical table stays as-is.
- The runner **regenerates** the trace every run (v2-tagged filename `traj_v2_sft_<priv>_17b.jsonl`), so
  it will NOT reuse the old-prompt traces already in `ab_opsd/`. Good.
- If gen or train dies, send agent1 the tail of `logs/abopsd_v2_sft_<priv>_17b_{gen,train}.log`.
