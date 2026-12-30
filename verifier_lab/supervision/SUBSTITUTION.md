# How much verdict supervision replaces an extra formalization?

**Historical pilot.** The one-pass schedule changed compute with label count. It stopped after 19 of the original 21 seed-73 endpoints. The remaining jobs and planned follow-ups below were superseded by the [fixed SFT and GRPO budgets](SUBSTITUTION_FIXED.md). Keep this protocol to reproduce pilot measurements only.

For each pair of sizes m < n, compare SFT on n formalizations to SFT on m followed by verdict-only GRPO on x additional problems. Report the first tested x to equal or exceed the SFT count of correct verdicts, the count of strictly faithful translations and both counts separately on the same checkpoint. A tie at zero means the smaller baseline already reaches the larger one. A miss at every tested x does not estimate what happens between or beyond the observations. A hit can disappear at the next budget. Also report the number of individual questions satisfying both metrics.

## Data and initial protocol

Use the [screened pool](PROVERQA_EXPANDED.md) of 4,325 training questions. For each seed, interleave shuffled easy, medium and hard questions from the original 925 with screened formalizations. Take nested prefixes of 32, 64, 128, 256 and 512. Shuffle all 3,813 remaining questions, take shared prefixes of up to 2,048 for GRPO and leave the last 1,765 unused. The original shuffle manifest is unchanged for reproducibility. Screening used reference formulas and verdicts upstream. The GRPO reward function only sees a generated translation and the supplied verdict. The policy sees the English problem with the same instruction at both stages. No choices or correct answers appear in the prompt.

Keep the existing 150-question development set and original verdict labels, with a sensitivity check on the subset whose rechecked formulas agree with the source. Leave all 300 test questions unused. This is exploratory work on a repeatedly inspected development set. Draw and optimization seed vary together. Within a seed, all arms share questions and initialization wherever their protocols coincide.

| Gold FOL | Passes | Question visits | SFT updates |
|---:|---:|---:|---:|
|32|8|256|176|
|64|4|256|88|
|128|2|256|44|
|256|2|512|86|
|512|2|1,024|172|

Keep the earlier checkpoint rule through 128 and use two full epochs for the two larger sets. Qwen3-1.7B uses rank-16 FP32 LoRA adapters with frozen BF16 base weights. SFT uses response-only loss and 0.00016 initial learning rate, decaying linearly by 80% over a nominal horizon 1.5 times the executed update count. GRPO starts with the active, unmerged adapter and fresh AdamW optimizer for every budget. The budget determines the linear decay from 0.0001 toward 0.00002. Use four full-vocabulary samples at temperature 0.8 per problem, with a limit of 768 tokens. Give one point for an exact verdict match and zero otherwise. Standardize within groups using population standard deviation plus 0.000001. Average clipped objectives over response tokens per rollout, then across all rollouts. Use two optimizer updates per batch with any mixed group, ratio clipping to [0.8, 1.2] and gradient norm clipping to 1. No teacher, KL penalty or reference formulas enter GRPO.

Seed 73 covers the four smaller starts crossed with 256, 512, 1,024 and 2,048 new verdicts, with refinements around crossings. For 32 and 64, compare 256 questions visited four times to 1,024 distinct questions. Both use 43 batches and the same first 256 questions. Seeds 137 and 293 repeat those comparisons, their SFT baselines and the 128 + 2,048 versus 256 comparison. The repeated-data arm shuffles the same 256 again before each additional pass. Equal visits need not imply identical token counts or numbers of nonzero advantages.

Increasing x also increases rollout compute and changes the learning rate at a given early visit. Use estimated linear-layer FLOPs on unpadded positions, excluding evaluation. Batched GRPO reuses first-update detached log probabilities for its old policy. The cached decoder uses the active adapter parameters, a right-padded causal prefill and variable length FlashAttention. BF16 batching and sampling can yield different generations from the earlier pilot.

Run `bash supervision/run_substitution.sh` from the project root. The script checks completed outputs before skipping jobs. The file `STOP` in the project root requests a stop between SFT runs or GRPO batches. Results live under `runs/substitution/s<seed>/n<size>/`.

## Adaptive rule and checks

For each pair of sizes, bracket the first positive hit for accuracy, strict faithfulness, and both marginal counts together on the initial grid. Add one distinct midpoint per bracket. If no match occurs, record it as unreached through 2,048. Do not use midpoint results to recurse. The tested midpoints are 128, 384, 768 or 1,536 where indicated. The 64 + 256 match at the first positive budget on seed 73 prompted a further confirmation of that setting on both other seeds.

Run `python -m paper.faithfulness.substitution` to join earlier readings and export new cases awaiting judgment. Enter document readings in `paper/faithfulness/substitution.tsv` or a decisive English clause error in `substitution_clauses.tsv` and run that command again. A matching clause error is only reused on the same question, number of lines, line position and parsed clause, allowing collision-free inflection changes and commutation. A missing judgment never receives a default pass. Run `python -m paper.faithfulness.substitution_report` for tables and follow-up choices, then `python -m supervision.substitution_followup` for outstanding comparisons. Rebuild after all midpoint runs and rate their outputs. Run `python -m paper.faithfulness.substitution_audit` to replay the logged rewards, verify saved adapters and recheck valid development verdicts with Z3.

The 32 + 512 match appeared before the pilot's 1,024-point budget. Include 32 + 512 in both confirmation seeds as well. The two early comparisons are exploratory choices after inspecting seed 73. Interpret performance on the remaining seeds separately from the discovery seed.

A diagnostic runs the solver again after removing any premise whose parsed formula is identical to the model's generated query. No reviewed development reference has an identical premise and query. This diagnostic can also flag a wrong query that repeats a genuine premise. It is a sensitivity check. All official verdict and faithfulness scores use the original text. Run `python -m paper.faithfulness.substitution_diagnostics` to export these cases, input composition, difficulty and answer breakdowns.
