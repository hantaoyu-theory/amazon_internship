# Can new ProverQA verdicts make up for fewer formalizations?

[Development scores](../../runs/verdict_curve/s73/PROGRESS.md) · [Plot](../../runs/verdict_curve/s73/curves.png) · [PDF](../../runs/verdict_curve/s73/curves.pdf) · [Compare translations](../../runs/verdict_curve/s73/review.html) · [Literature](../VERDICT_LITERATURE.md)

**32 demonstrations plus 1,024 fresh verdicts was the only tested combination to reach both 128-example SFT scores.** It tied on verdict accuracy at 118/150 and produced 63 strictly faithful translations against 59. Starting from 64 demonstrations, the largest budget came within one verdict and produced 61 faithful translations. These results do not establish that 32 is a better starting point or that the observed crossing generalizes.

![Verdict accuracy and strict translation faithfulness by number of additional questions](../../runs/verdict_curve/s73/curves.png)

## Results on 150 development questions

Correct, faithful, qualified and error counts refer to questions. “Both” counts questions with a correct verdict and a strictly faithful translation. Each GRPO group comprises four attempts. A mixed group contains at least one success and one failure. Compute is estimated model FLOPs for SFT and GRPO together relative to the 128-example SFT checkpoint, excluding evaluation and data preparation.

| SFT | Fresh verdicts | Correct | Faithful | Qualified | Error | Both | Mixed groups | GRPO updates | Compute |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **128** | **0** | **118** | **59** | 31 | 60 | 57 | — | 0 | 1.00× |
| 32 | 0 | 111 | 58 | 16 | 76 | 56 | — | 0 | 0.98× |
| 32 | 16 | 102 | 53 | 13 | 84 | 51 | 3 | 2 | 1.20× |
| 32 | 64 | 101 | 47 | 15 | 88 | 45 | 13 | 6 | 1.92× |
| 32 | 256 | 99 | 44 | 17 | 89 | 42 | 63 | 22 | 5.36× |
| **32** | **1,024** | **118** | **63** | 22 | 65 | 59 | 184 | 86 | 16.76× |
| 64 | 0 | 112 | 55 | 26 | 69 | 53 | — | 0 | 0.98× |
| 64 | 16 | 108 | 60 | 19 | 71 | 58 | 7 | 2 | 1.36× |
| 64 | 64 | 101 | 54 | 16 | 80 | 52 | 17 | 6 | 2.16× |
| 64 | 256 | 106 | 48 | 11 | 91 | 48 | 69 | 22 | 5.60× |
| 64 | 1,024 | 117 | 61 | 14 | 75 | 59 | 222 | 86 | 18.68× |

All six continuations at 16, 64 and 256 labels ended below their own SFT checkpoint on verdict accuracy. Both 1,024-label runs ended above it. The 64-example start first passed the faithfulness target with 16 answers, fell below it with 64 and 256, then passed again. None of its tested budgets reached the verdict target. For the 32-example start, the observed ratio is 1,024 extra verdicts for 96 fewer demonstrations, or **10.7 verdicts per forgone demonstration**. The coarseness of the grid, training variation and differences in compute prevent a general substitution claim.

## How robust is the apparent match?

These paired changes compare each 1,024-label run with 128-example SFT. The first row's 10 gains and 10 losses occurred on different problems despite the tie. For each contrast, a positive difference favors the GRPO run.

| SFT start | Metric | Gained | Lost | Difference in percentage points | 95% interval |
|---:|---|---:|---:|---:|---:|
| 32 | Verdict | 10 | 10 | 0.0 | −6.0 to +6.0 |
| 32 | Faithfulness | 14 | 10 | +2.7 | −4.0 to +9.3 |
| 64 | Verdict | 12 | 13 | −0.7 | −7.3 to +6.0 |
| 64 | Faithfulness | 17 | 15 | +1.3 | −6.0 to +8.7 |

- **Data quality.** When restricted to the 140 questions with agreement between the revised formalization and the source label, the 128-example reference scores 115 correct / 57 faithful. The corresponding counts are 114 / 60 for 32 + 1,024 and 111 / 60 for 64 + 1,024. Neither clears both targets on that subset.
- **Metric choice.** The 32 + 1,024 model has more strict successes than the reference but also more errors, 65 versus 60. It has fewer qualified readings. Giving qualified cases full credit changes the comparison to 85/150 versus 90/150. This is why the three categories are retained. Of the 118 correct verdicts, 38 accompanied a definite translation error versus 33 for the reference.
- **Difficulty.** The 32 + 1,024 model scores 45 / 33 on easy, 39 / 21 on medium and 34 / 9 on hard. The reference scores 44 / 34, 42 / 19 and 32 / 6, respectively, with each count out of 50. Global recovery can coexist with low absolute faithfulness on hard cases.
- **Use of the new answers.** For 32 + 1,024, 722 groups were uniformly successful and 118 uniformly unsuccessful. Of the 184 mixed groups, 96 included a competing valid verdict and 88 only invalid or inconsistent alternatives to a correct answer. For 64 + 1,024 the corresponding counts are 689, 113, 115 and 107. Only mixed groups provide a direct policy-gradient term. Each unique answer is still counted in the acquisition budget.

The final replay checked 10,880 rollouts in 2,720 groups, including repeated prefixes across separate runs. It recalculated predictions and binary rewards from the stored text, cross-checked valid solver outcomes with Z3, and matched the logs for group variation, updates, adapter hashes and compute. All 1,650 development outputs were scored. Among 965 unique question–output pairs, 415 reused earlier reviews and 550 received new readings. One intermediate 32 + 64 rating changed from faithful to qualified on rechecking a bare “either … or” in hard 291. The table reflects that correction.

## Question and endpoints

Given a model trained on 32 or 64 English-to-FOL demonstrations, how many additional questions labeled only True, False or Unknown let it achieve the performance of SFT on 128 demonstrations? The [fixed reference](PROVER_CURVE.md) answers 118 of 150 development questions correctly and faithfully translates 59 of 150. We compare each rate separately and also require both rates at the same budget. The number of examples with **both properties on the same question** is a separate statistic. It is 57 for the reference.

We count the first observed match at 0, 16, 64, 256 or 1,024 extra verdicts without assuming monotone improvement. A first crossing in this grid is descriptive. It establishes neither a minimum nor statistical equivalence. The initial gaps in faithfulness are only one and four questions. The [paired differences](../../runs/verdict_curve/s73/pairs.csv) include gains, losses and 95% percentile intervals from 20,000 paired resamples, each drawing 50 questions within each difficulty level. Uncertainty over training seeds, budget selection, checkpoint choice and reviewer judgments is outside these intervals. There was no test-set evaluation.

## What stays fixed

The model is Qwen3-1.7B with the existing unmerged LoRA adapter. All three checkpoints stop at 47.31% of their scheduled SFT steps on the [same nested sets](../../runs/fixed_sft/s73/design.json). The zero-verdict scores reuse their exact saved greedy outputs. These checkpoints were chosen after inspecting development curves. They do not maximize every endpoint.

| SFT examples | SFT updates | Epochs | Estimated SFT FLOPs | Correct verdict | Strictly faithful |
|---:|---:|---:|---:|---:|---:|
| 32 | 176 | 8 | 8.37 × 10¹⁴ | 111 | 58 |
| 64 | 88 | 4 | 8.33 × 10¹⁴ | 112 | 55 |
| 128 | 44 | 2 | 8.53 × 10¹⁴ | 118 | 59 |

An earlier pilot on a smaller pool was set aside. All nonzero budgets here start again from the corresponding SFT weights. The [expanded data audit](../../supervision/PROVERQA_EXPANDED.md) explains the source disagreements, candidate formalizations and screening. Of 6,050 training records, 4,325 passed the screen and 4,272 remained after excluding both smaller SFT sets. We shuffled once with seed 73. Both starts receive the same prefixes of that order. They overlap the **separate** 128-example comparator on 0, 1, 3 and 18 questions respectively. The largest prefix contains 203 original and 821 reconstructed-source questions. The training pipeline sees only their English and source verdict.

The original SFT checkpoints use the historical normalized FOL. The new audit revised formulas for 7, 15 and 30 of their examples. Our updated readings yield a different verdict for 4, 8 and 11 examples respectively. The [slices](../../runs/verdict_curve/s73/slices.csv) separate the 140 development questions for which the new reading agrees with the answer from the 10 disputed cases. No labels were changed to make the models look better.

## GRPO and verification

Each run uses one pass, four rollouts per question at temperature 0.8, and a limit of 768 generated tokens. The reward is one exactly when the solver returns the supplied answer. Invalid and inconsistent theories receive zero, even for an Unknown label. There is no teacher or FOL-based reward. Reference-assisted filtering upstream means these are experiments in how to use a curated dataset. A full accounting of annotation cost would include the screening work.

The first batch contains 16 questions, later batches up to 24. Budgets therefore use 1, 3, 11 and 43 batches respectively. A fresh AdamW optimizer starts at 10⁻⁴. For zero-based batch index i and total B, the rate is 10⁻⁴ × (1 − 0.8 i / B). There are two optimizer updates for a batch with any mixed-reward group. Uniformly successful or unsuccessful groups give zero advantages. The [group audit](../../runs/verdict_curve/s73/groups.csv) distinguishes mixed groups with different valid verdicts from those where all failures are syntactically invalid or inconsistent. These counts depend on sampled trajectories. Increasing label count also increases rollout work and changes the schedule. The comparison describes a training recipe at each budget.

All policies decode the same 150 English questions greedily. The verdict uses the raw translation. A separate diagnostic compares normalized formulas to the earlier reference with Z3. The [strict English review](DIRECT.md) instead requires every assertion, including irrelevant ones, and the query to be preserved. A material assumption about scope, domain or wording receives a qualified rating and no strict credit. An error in a single clause or a parse failure fails the document. This is AI review. Identical question and output pairs inherit earlier judgments. For changed versions the reviewer compared the English against the output, using previously checked clauses, inspecting differences and recording at least one decisive error for failed examples. The reviewer knew the run being checked. A blind second opinion on the student outputs is still missing.

## When correct answers hide lost rules

An exploratory check found that the 64 + 256 model often restricted a rule about everyone to one individual. For [medium 407](../../runs/verdict_curve/s73/review.html#a=64-0&b=64-256&search=medium:407:q), the only change to the SFT output was the translation of “Anyone who keeps records and shares updates is transparent.”

| Model | Rule | Solver answer to “Wilson is trustworthy” |
|---|---|---|
| 64 SFT | ∀x ((keep_records(x) ∧ share_updates(x)) → transparent(x)) | Unknown |
| 64 SFT + 256 verdicts | (keep_records(Wilson) ∧ share_updates(Wilson)) → transparent(Wilson) | Unknown |

The two theories differ on what follows for someone else who keeps records and shares updates. Neither mentions a rule connecting transparency to trustworthiness. A reward based on this query gives both versions full credit.

I checked for the same pattern in all 96 questions with a universal premise in both versions of the reference. The [script](verdict_curve_scope.py) looks for a parsed one-variable rule shared by both references and a valid output containing the same rule applied to a single constant. It ignores capitalization of predicate names and the order of commutative operands. It excludes cases where either reference also has an instance with that structure, or where the student retained the corresponding universal. It misses many synonymous rewrites. A positive match flags a possible substitution to inspect against the English.

The check flags 4 questions after 64-example SFT and 25 after 256 extra labels. I reviewed the English and matched clauses for all 25. Fourteen still got the verdict right. Among 23 newly flagged questions, 11 had been strictly faithful before GRPO, and seven of these 11 kept the correct verdict. These observations concern a particular run. They do not show GRPO always favors this error. [Counts](../../runs/verdict_curve/s73/scope.csv) · [Matches](../../runs/verdict_curve/s73/scope_examples.csv) · [Side-by-side examples](../../runs/verdict_curve/s73/review.html#a=64-0&b=64-256&filter=instance)

## Reproducing the analysis

The deterministic [design](../../runs/verdict_curve/s73/design.json) records starting adapter digests, held-out IDs, training order and the frozen data manifest. The [training audit](../../runs/verdict_curve/s73/training.csv) checks saved rollouts, binary rewards, batch logs and weight changes. The [scores](../../runs/verdict_curve/s73/summary.csv), [answer breakdown](../../runs/verdict_curve/s73/outcomes.csv), [crossings](../../runs/verdict_curve/s73/crossings.csv), [annotations](verdict_curve.tsv) and [all outputs](../../runs/verdict_curve/s73/translations.csv) can be inspected without a model.

From the verifier_lab directory with the original SFT adapters, data and reviewed outputs in place, the following commands check the design, reproduce the runs if missing and regenerate the tables. A new generation whose text differs requires a new English judgment before final scoring.

```bash
source env.sh
python -m supervision.verdict_curve preflight
python -m supervision.verdict_curve run
python -m paper.faithfulness.verdict_curve --refresh --final
python -m paper.faithfulness.verdict_curve_audit --final
python -m paper.faithfulness.verdict_curve_report --final
python -m paper.faithfulness.verdict_curve_bundle
```
