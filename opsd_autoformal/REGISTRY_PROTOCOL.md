# RUN REGISTRY PROTOCOL — mandatory for inst1/inst2/inst3

**Problem this fixes:** run tags (`b1`, `pqa_opsd`, `sd_gold`, `softsft_pq`…) are ambiguous; accuracy numbers
in memory/docs come from inconsistent scorers (stored `answer_correct` vs canonical z3 vs Vampire) and
disagree by 10-20pt. We kept confusing deprecated/clipped runs with valid ones. The registry is the SINGLE
SOURCE OF TRUTH: one JSON per run, canonical config + provenance + FRESHLY re-derived metrics + status.

Location: `s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/runs/<run_id>.json`
`run_id = <dataset>__<family>-<size>__<objective>__<privilege>__<instance>`
objective ∈ {base, hard_sft, soft_sft, opsd, dpo} · privilege ∈ {none,gold,skeleton,vocab,ladder,ladderR,contrastive,diagnostic}

## EVERY instance, EVERY run — do this (registry.py is in repo root):

1. **Before starting**, pull the registry so you don't duplicate:
   `python registry.py pull && python registry.py list --valid-only`
2. **After a run's evals finish**, register it (one line, fill the config you used):
   ```
   python registry.py add --dataset proverqa --family qwen3 --size 8b \
     --objective opsd --privilege gold --policy on --instance inst2 \
     --tag <your_eval_tag> --eval-glob 'results/eval_<tag>_s*.jsonl' \
     --clip 1e9 --steps 300 --lr 5e-6 --temperature 1.1 \
     --train-script <script.sh> --notes "<one line: noclip Tier-3, etc>"
   ```
3. **Re-derive metrics FRESH** (never type a number from memory):
   `python registry.py rescore <run_id> --testset data/proverqa_test.json`
   (uses canonical `verify.verdict_of` z3, peak over steps — the ONE scorer we all use)
4. **Upload the eval jsonls** to your inbox AND **push the registry**:
   `aws s3 sync results/ s3://.../inbox/<inst>/... --include "eval_<tag>_*"`
   `python registry.py push`
5. If a run is **wrong/clipped/buggy**, do NOT delete silently — mark it:
   `python registry.py deprecate <run_id> --reason "<why>"` then push.

## Rules
- **Canonical scorer only.** `acc_peak` in the registry = `verdict_of` re-derived from `full_text` vs gold,
  peak over steps. Stored `answer_correct` and old memory numbers are NOT authoritative.
- **One run_id per (dataset,family,size,objective,privilege,instance).** Re-runs overwrite (register again).
- **Deprecate, don't delete**, so the mistake is recorded. Deprecated runs never enter tables.
- **Coordinator (inst1) re-derives** everything before it goes in a paper table; instance-reported numbers are provisional until registry-rescored.

## Known cleanups already done (2026-07-26)
- `b1_*` (all sizes) = clipped@150 + buggy id-join OPSD → DEPRECATED.
- `pqa_opsd_8b` = does NOT re-derive under canonical scorer (acc→0) → NOT a usable OPSD-gold trace; investigate/regenerate.
- Memory numbers (OPSD-gold 84.7, soft-SFT 85.3) were stored-scorer, not canonical → superseded by registry rescore.
