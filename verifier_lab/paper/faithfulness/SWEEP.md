# When should SFT give way to binary GRPO?

The [completed allocation comparison at 1e-4](ALLOCATION_LR.md) covers all six SFT switch points and the continued SFT control.

[Allocation plot](../../runs/clean192/s73/sweep/allocation.png) · [Compare translations](../../runs/clean192/s73/sweep/review.html) · [Summary CSV](../../runs/clean192/s73/sweep/summary.csv) · [All ratings](../../runs/clean192/s73/sweep/translations.csv)

**The five-epoch SFT checkpoint already matched the best full-budget scores on all three metrics.** It used 3.5323 × 10¹⁵ estimated model FLOPs, or 73.6% of the target. Switching after only one SFT pass cost 15 correct verdicts and 25 faithful translations relative to continued SFT. Starting GRPO after four to six passes gave one more faithful translation than continued SFT. With a single seed and 96 development questions, that small gap does not establish an advantage for GRPO.

## Results at matched compute

All scores are counts out of 96. The SFT share uses the realized total for each run. Every total was within 1.01% of the target of 4.8 × 10¹⁵ estimated model FLOPs, inside the planned 5% tolerance.

| SFT epochs before GRPO | SFT share | Total FLOPs (10¹⁵) | Verdict correct | Faithful | Passed Z3 |
|---|---:|---:|---:|---:|---:|
| 1 | 14.7% | 4.8158 | 73 | 47 | 43 |
| 2 | 29.3% | 4.8188 | 88 | 70 | 64 |
| 3 | 44.2% | 4.7983 | 88 | 72 | 66 |
| 4 | 58.3% | 4.8480 | 88 | 73 | 68 |
| 5 | 73.5% | 4.8054 | 88 | 73 | 69 |
| 6 | 87.9% | 4.8239 | 88 | 73 | 68 |
| Continued SFT only | 100% | 4.8023 | 88 | 72 | 67 |

![Verdicts, faithfulness and Z3 before and after each switch](../../runs/clean192/s73/sweep/allocation.png)

### What did the GRPO stage change?

All GRPO branches here started at 5e-6. In a [separate learning rate comparison](LR_SWEEP.md), increasing that rate after one SFT epoch improved both verdict accuracy and faithfulness.

For the one-epoch branch, a [separate frozen-checkpoint diagnostic](GRPO_DIAGNOSIS.md) measures changes in the probability of a passing translation using fresh samples on training and development prompts. It also checks the original GRPO batches and gold token loss.

Each arrow follows the same branch from its lower-compute SFT start to its final policy. These are paired diagnostics. The table above compares equal budgets. [Per-question gains and losses](../../runs/clean192/s73/sweep/paired.csv)

| SFT epochs | Verdict correct | Faithful | Passed Z3 | Texts changed | Faithful gained / lost |
|---:|---:|---:|---:|---:|---:|
| 1 | 74 → 73 | 47 → 47 | 44 → 43 | 7 | 1 / 1 |
| 2 | 88 → 88 | 70 → 70 | 64 → 64 | 4 | 0 / 0 |
| 3 | 89 → 88 | 72 → 72 | 66 → 66 | 3 | 0 / 0 |
| 4 | 88 → 88 | 71 → 73 | 67 → 68 | 2 | 2 / 0 |
| 5 | 88 → 88 | 73 → 73 | 69 → 69 | 3 | 1 / 1 |
| 6 | 88 → 88 | 72 → 73 | 66 → 68 | 3 | 1 / 0 |

No GRPO branch fixed a wrong development verdict relative to its own start. The largest movement in faithfulness came from the second SFT pass, which raised the count from 47 to 70. GRPO after five passes swapped one faithful translation for another, leaving the totals unchanged. The six-pass branch recovered one omitted ProntoQA rule. None of these comparisons shows whether a different GRPO learning rate or reward would change the result.

### Final scores by dataset

Each cell gives **verdict correct / faithful / passed Z3** out of 32. [All 13 checkpoints by dataset](../../runs/clean192/s73/sweep/checkpoints.csv)

| SFT epochs before GRPO | ProverQA | ProofWriter | ProntoQA |
|---|---:|---:|---:|
| 1 | 18 / 6 / 3 | 29 / 18 / 17 | 26 / 23 / 23 |
| 2 | 24 / 11 / 5 | 32 / 27 / 27 | 32 / 32 / 32 |
| 3 | 24 / 12 / 6 | 32 / 29 / 29 | 32 / 31 / 31 |
| 4 | 24 / 12 / 7 | 32 / 30 / 30 | 32 / 31 / 31 |
| 5 | 24 / 11 / 7 | 32 / 30 / 30 | 32 / 32 / 32 |
| 6 | 24 / 12 / 7 | 32 / 29 / 29 | 32 / 32 / 32 |
| Continued SFT only | 24 / 12 / 7 | 32 / 28 / 28 | 32 / 32 / 32 |

All five switches after at least two SFT passes produced 24 correct verdicts on ProverQA and 64 correct across the other two datasets. Translation quality still varied. For example, the four-epoch branch had 73 faithful translations, seven qualified readings and 16 errors. Nine of those errors still produced correct verdicts.

## Which questions give GRPO a learning signal?

[Compute and question counts](../../runs/clean192/s73/sweep/signal.png) · [Group statistics](../../runs/clean192/s73/sweep/groups.csv) · [Every visit in training order](../../runs/clean192/s73/sweep/visits.csv)

A binary reward gives GRPO a contrast only when at least one of the four samples passes and one fails. An earlier switch can uncover more of these questions. Which questions become informative depends on the dataset.

| SFT epochs | GRPO visits | Mixed visits | Distinct questions with mixed rewards | GRPO updates | GRPO FLOPs spent on uniform groups |
|---:|---:|---:|---:|---:|---:|
| 1 | 189 | 77 | 77 | 16 | 20.3% |
| 2 | 267 | 44 | 39 | 24 | 48.9% |
| 3 | 231 | 26 | 25 | 18 | 56.2% |
| 4 | 186 | 19 | 19 | 12 | 60.6% |
| 5 | 108 | 12 | 12 | 10 | 54.5% |
| 6 | 51 | 6 | 6 | 6 | 53.6% |

Uniform groups still cost rollout compute. Mixed groups also incur old-policy scoring and two training passes. This is why the one-epoch branch, which had the largest GRPO budget, visited fewer prompts than the two-epoch branch. The final column divides rollout FLOPs on uniform groups by all **GRPO** FLOPs. The [plot](../../runs/clean192/s73/sweep/signal.png) uses the full SFT plus GRPO budget as its denominator.

The first 51 training questions were common to all six branches, with 17 from each dataset. On these questions, the six switches had 20, 6, 6, 6, 7 and 6 mixed groups in order. The final three switches drew all their mixed groups in this subset from ProverQA.

To separate this pattern from how many visits fit in each budget, compare the first **186 visits in the same order** for the one- through four-epoch switches. This is the longest common sequence for these four runs. Each covers the same 62 distinct questions per dataset. The counts below divide each set of 62 into groups with four failures, mixed rewards and four passes, in that order.

| SFT epochs | ProverQA | ProofWriter | ProntoQA |
|---:|---:|---:|---:|
| 1 | 41 / **17** / 4 | 11 / **29** / 22 | 4 / **30** / 28 |
| 2 | 26 / **24** / 12 | 1 / **7** / 54 | 0 / **3** / 59 |
| 3 | 24 / **15** / 23 | 0 / **4** / 58 | 1 / **3** / 58 |
| 4 | 21 / **16** / 25 | 0 / **2** / 60 | 0 / **1** / 61 |

The second SFT pass coincided with **more** mixed groups on ProverQA, from 17 to 24. At the same time, mixed groups across ProofWriter and ProntoQA fell from 59 to 10 as most groups began passing all four times. After four SFT passes, 21 ProverQA groups still failed four times. These hard examples receive the same zero advantage as the examples that always pass. Each measurement uses on-policy samples, so it reflects learning during GRPO as well as the starting policy.

This helps explain why the number of mixed groups alone is a poor criterion for choosing when to switch. A testable hypothesis for label allocation is that additional demonstrations are particularly useful on questions where no sampled solution passes. The present experiment uses gold FOL everywhere and cannot test a mixture of gold FOL and verdict-only labels.

## Two examples where verdicts missed a change

The four-epoch GRPO run changed only two decoded texts relative to its own switch. Both verdicts were already correct.

- **ProverQA easy 297.** The English says that Samuel is a respected community leader. Before GRPO, the model replaced that fact with the query's claim that Samuel preserves cultural traditions. Afterward, it restored the leadership fact and left the conclusion to the solver. The corrected translation still failed the fixed-vocabulary Z3 test because it used `share_wisdom` for `share_wisdom_with_others`.
- **ProofWriter AttNoneg-OWA-D5-370 Q7.** The model restored the missing rule that quiet people are round. The question asks whether Anne is smart. Another premise already states that Anne is round. The restored rule improved both the English review and the Z3 check.

Continued SFT also got both translations right. The four-epoch branch's one-question net advantage over continued SFT came from **other questions**. It preserved the bear as the object of a chase and the universal scope of a rule about liking the mouse in two ProofWriter stories. It omitted the lorpus-to-wumpus rule on ProntoQA validation 196. These three differences were already present at the four-epoch switch.

## Design

We held the training data fixed at **192 cleaned gold translations**, with 64 distinct contexts each from ProverQA, ProofWriter depth 5 under open-world semantics and ProntoQA. The model was Qwen3-1.7B with rank-16 LoRA and seed 73. Training used no source verdicts or teacher. Each comparison used the same 32 development questions per dataset. This sweep performed no test evaluation. The earlier [naming cleanup](../../supervision/CLEAN.md) used aggregate predicate inventories across splits.

We followed one saved SFT trajectory. The first three epochs used batches of six questions and a starting learning rate of 0.00016. SFT computed the loss on the target completion only. At epoch three the original run merged that adapter into BF16 weights and began a fresh SFT adapter and optimizer with batches of 24 and a starting rate of 0.00006. Both stages decayed the rate linearly. The control trained for 729 more question presentations after the initial 576, giving 6.797 passes in total.

Each GRPO branch started from the merged weights at the end of one through six full SFT passes. The first two checkpoints inherit the three-epoch schedule. The later checkpoints inherit the continued SFT schedule. We kept the final adapter active during evaluation to preserve small updates. The [earlier audit](VERIFY_CLEAN.md) supplies the three-epoch branch and the continued SFT control. It also explains the precision issue with merging the final adapter. Four to six epochs involve an extra intermediate BF16 merge, so the comparison is specific to these training schedules.

GRPO sampled four translations per visit at temperature 0.8, with up to 24 questions per batch and an initial learning rate of 0.000005. After [name normalization](../../supervision/CLEAN.md), the [binary reward](../../supervision/binary_reward.py) was one only if every ordered premise and the separate query were logically equivalent to their gold counterparts in a fixed vocabulary. A parse error or different number of premises scored zero. A solver timeout would interrupt training. Groups with both rewards contributed to two clipped optimizer updates per batch. Batches with no such group skipped optimization. The order was balanced across datasets. A branch could stop partway through a pass, since SFT had already used every question.

We charged the full cost of each SFT prefix to every branch that used it. The [model FLOP estimate](../../supervision/flops.py) counts linear projections on unpadded tokens for SFT, rollout generation, old-policy scoring and training. It excludes attention score products, padding, CPU verification and development evaluation. The final batch is charged in full. Shares use actual estimated totals, so they can differ slightly from the planned percentages.

## Reading the metrics

- **Verdict** counts correct solver answers from the raw greedy translation. An invalid output counts as incorrect.
- **Faithful** requires the complete story and query to agree with the English under the [review rubric](DIRECT.md). Consistent aliases are acceptable. Interpretations requiring extra assumptions are marked qualified and excluded from this count. This was one AI review without independent human validation.
- **Z3** applies the same binary test used during GRPO. It is sensitive to vocabulary and premise order. A meaningful translation can fail this test, and matching a reference can inherit its interpretation of ambiguous English.

The 13 checkpoints produced 1,248 outputs with 192 distinct question and translation pairs. We reused 121 prior reviews linked by ID and text hash, including verified naming changes. The [71 new notes](sweep.tsv) compare the student output with the source English. Repeated texts for the same question receive the same rating. These are paired descriptive results for one seed on previously inspected development questions. A one-question difference is 1.04 percentage points overall or 3.13 points within a dataset. Small differences cannot establish an optimal allocation or equivalence between algorithms.

## Reproduce the analysis

The training audit replayed all **4,128** binary rewards. An independent grounding check agreed on the 3,969 parseable rollouts, including 3,160 that passed. The other 159 were rejected as invalid. During this audit we corrected two assumptions in the independent checker. It now respects alternative names for a bound variable and keeps a biconditional intact during tokenization. The training reward already handled both cases correctly. All recorded rewards were retained.

From the project root with the saved runs and local environment, these commands audit and score the existing files on CPU.

```bash
source env.sh
python -m supervision.sweep_audit
python -m paper.faithfulness.sweep queue
python -m paper.faithfulness.sweep report
python -m paper.faithfulness.sweep_view
```

The [runner](../../supervision/clean_sweep.py) records the [frozen design](../../runs/clean192/s73/sweep/design.json). The [training audit](../../runs/clean192/s73/sweep/training.json) records adapter checksums, token costs, reward groups and updates. The [question-level differences](../../runs/clean192/s73/sweep/comparison.json) list gains and losses against both the switch checkpoint and continued SFT. The [offline reader](../../runs/clean192/s73/sweep/review.html) allows filtering by dataset, changed verdicts and translation errors.
