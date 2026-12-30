# How many verdicts can replace a gold translation?

On ProverQA, the answer depends on the metric. With 64 gold translations, 1,024 new verdicts brought the student to 121 correct verdicts and 79 faithful translations, above the 256-gold SFT reference of 120 and 75. Starting from 256 gold translations, adding 2,048 verdicts increased accuracy by 13 questions while reducing faithfulness by 18. These are observed results on one training seed and the same 150 development questions. They motivate checking which results repeat before proposing a substitution rate.

[Training protocol](../../supervision/SUBSTITUTION_FIXED.md) · [All runs](../../runs/substitution_fixed/PROGRESS.md) · [Compare English and generated formulas](../../runs/substitution_fixed/review.html) · [Original grid](../../runs/substitution_fixed/initial_summary.csv) · [Paired comparisons on the original grid](../../runs/substitution_fixed/initial_paired.csv)

## Original grid on seed 73

Each cell gives the number of correct solver verdicts and the number of strictly faithful translations, each out of 150. A single checkpoint must reach both marginal counts to match a larger SFT reference. An additional measure counts questions where the model achieves both on that same question.

| Gold translations | SFT only | +256 verdicts | +512 | +1,024 | +2,048 |
|---:|---:|---:|---:|---:|---:|
| 32 | 101 / 56 | 117 / 60 | 111 / 52 | 114 / 62 | 121 / 43 |
| 64 | 103 / 61 | 50 / 0 | 122 / 70 | 121 / 79 | 120 / 82 |
| 128 | 117 / 74 | 117 / 54 | 86 / 45 | 125 / 68 | 124 / 63 |
| 256 | 120 / 75 | 122 / 71 | 123 / 71 | 122 / 71 | 133 / 57 |
| 512 | 120 / 83 | — | — | — | — |

![Verdict accuracy and strict faithfulness by gold translations and distinct verdicts](../../runs/substitution_fixed/curves.png)

The initial grid contains 16 GRPO continuations. Compared with their own starting checkpoints, 13 gained correct verdicts. Five of those also gained faithful translations. The remaining eight gained correct verdicts while losing faithful translations. Ten continuations reached 512-gold SFT on verdict accuracy. None reached it on strict faithfulness. All four 2,048-verdict runs improved accuracy, and only the one starting from 64 gold improved faithfulness.

The [initial crossings](../../runs/substitution_fixed/grid_crossings.csv) are sensitive to how we define success. For 32 gold, 256 verdicts already matched the 128-gold reference on accuracy. Even 2,048 failed to match it on faithfulness. For 64 gold, 1,024 and 2,048 verdicts both cleared the two scores for 128 and 256 gold. The larger run tied 512-gold SFT in accuracy, was one question behind on faithfulness and four behind on getting both right on the same question. The pair differed on 16 verdict outcomes despite the tie, with eight changes in each direction.

## Catching up to each larger SFT model

![Verdict accuracy and strict faithfulness against each larger SFT baseline](../../runs/substitution_fixed/catchup.png)

Read a column as a fixed target trained on *n* gold translations. Each color starts with *m* < *n* gold translations. At *x* = 0 the score is SFT alone. Each other marker is a separate GRPO continuation using *x* distinct verdict labels. A ring marks an observed match on both marginal scores at the same checkpoint. The colored lines connect different training runs. They do not imply that a budget between two measured points would reach the target or that a match will persist.

The [score differences](../../runs/substitution_fixed/catchup_gaps.png) count how many more or fewer questions the smaller model answers correctly and translates faithfully. A difference of 0 denotes a tie. The [comparison across seeds](../../runs/substitution_fixed/catchup_repeats.png) uses only settings with repeat runs and a larger SFT model on the same seed. The [underlying CSV](../../runs/substitution_fixed/catchup.csv) separates the initial verdict budgets from the follow-up sizes.

## Accuracy during training

| SFT baseline | Verdict accuracy | Strict faithfulness | Smaller starts |
|---|---:|---:|---|
| 128 gold | [78.0%](../../runs/substitution_fixed/accuracy_128.png) | [49.3%](../../runs/substitution_fixed/faithfulness_128.png) | 32, 64 |
| 256 gold | [80.0%](../../runs/substitution_fixed/accuracy_256.png) | [50.0%](../../runs/substitution_fixed/faithfulness_256.png) | 32, 64, 128 |
| 512 gold | [80.0%](../../runs/substitution_fixed/accuracy_512.png) | [55.3%](../../runs/substitution_fixed/faithfulness_512.png) | 32, 64, 128, 256 |

The [verdict accuracy](../../runs/substitution_fixed/accuracy_512.png) and [strict faithfulness](../../runs/substitution_fixed/faithfulness_512.png) figures compare the initial grid with the 512-gold SFT reference. The dashed reference ends where GRPO begins. The underlying [measurement table](../../runs/substitution_fixed/stages_points.csv) and [per-question reviews](../../runs/substitution_fixed/stages_translations.csv) cover the base model, all 21 halfway points and all 21 endpoints. For 64 gold and 2,048 verdicts, faithfulness rose from 61 to 64 to 82. These measurements cannot locate the onset of the late improvement. The [additional checkpoints on seed 293](../../runs/substitution_fixed/accuracy_seed293.png) belong to a different training sample.

The [checkpoint table](../../runs/substitution_fixed/ACCURACY.md) gives counts out of 150. The [SFT plot](../../runs/substitution_fixed/accuracy_sft.png) and [GRPO plot](../../runs/substitution_fixed/accuracy_curves.png) use each stage's share of actual estimated training FLOPs. The initial grid has a single intermediate measurement per stage, between 49.7% and 51.3%. The horizontal axis resets when GRPO begins. Each evaluation is a fresh greedy translation of the same development questions, with shared starting checkpoints evaluated once.

![Development verdict accuracy at the start, halfway point and end of GRPO](../../runs/substitution_fixed/accuracy_curves.png)

- From halfway to the end of SFT the change in correct verdicts was +1, −3, +1, 0 and +2 for 32 through 512 gold translations. Accuracy can remain flat while faithfulness changes. For 512 gold the [halfway review](../../runs/substitution_fixed/half.csv) counted 72 faithful translations, rising to 83 at the end.
- From the start to halfway through GRPO, 13 of 16 runs improved their accuracy, with a median change of +9 correct. From halfway to the end, 11 improved, with a median change of +2.5. Over that second interval, the 16 changes sum to −15. A single drop of 65 dominates the mean.
- For 64 gold and 256 verdicts the count went from 103 to 115 to 50. No parseable development output at halfway included an exact copy of its query in the premises. By the end 145 did. The [training logs](../../runs/substitution_fixed/training_windows.csv) place a surge in query copies among sampled rollouts between 50% and 70% of GRPO compute. For 128 gold and 512 verdicts, accuracy had already dropped by halfway, from 117 to 80, and recovered to 86. The 768-token limit was reached on 0, 35 and 28 development questions, respectively.
- At the halfway mark the 2,048-verdict models had seen 1,488, 1,632, 1,560 and 1,584 distinct questions, respectively, in ascending order of gold pool size. All smaller verdict pools had already completed at least one pass. The [individual measurements](../../runs/substitution_fixed/accuracy_points.csv) distinguish pool size from cumulative coverage. The halfway scores help describe training and are excluded from the label substitution thresholds.

## What the comparison holds fixed

Every SFT start uses about 3.316 × 10¹⁵ estimated model FLOPs. Every continuation adds 36 × 10¹⁵. At a fixed starting point, increasing the number of distinct verdicts thus replaces repeated exposure with new questions under a common GRPO budget. The comparison to a larger SFT-only model allows extra computation in exchange for fewer gold translations. It also changes the number of distinct questions. Neither annotation cost nor the pure effect of replacing a label on the same question is identified.

Passes are approximately inverse in data size. Actual responses and the fraction of groups with nonzero advantage affect the cost of each visit. For example, the 128 + 512 run used 3.80 passes and the 128 + 1,024 run used 3.82, even though they shared a compute target. Their mean development lengths were 350 and 178 tokens. During training, 562 of 1,948 groups versus 348 of 3,911 groups required gradient updates. See the [audit](../../runs/substitution_fixed/training.csv) and [rollout statistics by compute decile](../../runs/substitution_fixed/training_windows.csv). The cost proxy counts unpadded linear projections and excludes attention, solver calls and evaluation.

The Qwen3-1.7B student learns only the response tokens during SFT. GRPO generates four completions on each visit to a separate verdict-only question and gives 1 if the solver agrees with the source answer, 0 otherwise. Each row restarts from one SFT adapter. The smaller verdict pools are nested within the larger ones, with all 512 candidate gold questions excluded. The 4,325 screened training questions include original and reconstructed records. The 300 test questions stay held out.

## What the verdict misses

The following diagnostics are exploratory. They were chosen after inspecting the first failures. Their counts do not establish the cause of a training trajectory.

- With 256 gold and 2,048 verdicts, accuracy improved by 8.7 percentage points (paired 95% interval +3.3 to +14.0) and strict faithfulness fell by 12.0 points (−19.3 to −5.3). The count satisfying both on the same question fell from 72 to 56. In 26 of 65 English statements saying “or both,” the model produced the reference clause with inclusive OR changed to exclusive OR. Its SFT start had zero such substitutions. The affected 21 questions still yielded 18 correct verdicts. The [clause comparison](../../runs/substitution_fixed/or_both_details.csv) requires matching predicates and structure after normalization and misses other rewrites.
- With 32 gold and 2,048 verdicts, 69 of 96 outputs for questions with a universal reference rule contained no universal quantifier. Fifty of those 69 yielded the correct verdict. The [scope diagnostic](../../runs/substitution_fixed/universal_scope.csv) counts five such omissions at the SFT start, including invalid outputs.
- With 64 gold and 256 verdicts, 145 parseable outputs put the query in the premises. One further malformed output contained two copied queries. In the last tenth of GRPO compute, zero of 832 sampled groups had variable reward and the optimizer took no steps. With 128 gold and 512 verdicts, 28 development outputs hit the 768-token cap and were invalid. Of the 34 verdicts that changed from correct to incorrect, 17 hit the cap. See the [query copies](../../runs/substitution_fixed/query_copy.csv) and [verdict changes](../../runs/substitution_fixed/transitions.csv). Both runs remain in the grid.

## Reading the evidence

The [scoring guide](../curves/faithfulness_512.md) breaks down the 512-gold result by translation rating and verdict. Of 120 correct verdicts, 81 had fully faithful translations, 29 were qualified and 10 contained a clear error. Another two faithful translations produced a different verdict from the dataset answer. The plot counts all 83 faithful translations out of 150 (55.3%).

We require the entire English context and query to be preserved. An ambiguous translation receives a separate qualified rating, which does not count toward strict faithfulness. The [review](../../runs/substitution_fixed/translations.csv) uses a single AI assessment, with prior readings reused for identical outputs, equivalent normalized formulas and previously checked decisive errors. Malformed formulas fail. There is no independent blinded human assessment. Even if all qualified readings are accepted, the 256 + 2,048 run drops from 110 to 71 acceptable translations compared with its SFT start.

On the subset of 140 questions where solving the rechecked FOL agrees with the source verdict, the 64 + 1,024 model still clears 256-gold SFT (121 / 76 versus 120 / 72). The 64 + 2,048 model misses its accuracy (118 / 78). All headline scores use the original 150 questions and verdicts.

The intervals resample the same development questions within each difficulty and condition on the fitted models. They exclude uncertainty from training seeds, reviewer judgment and exploring several comparisons. For example, the 64 + 1,024 differences from 256-gold SFT are +0.7 points on accuracy (−3.3 to +5.3) and +2.7 on faithfulness (−2.7 to +8.0). An observed match is a descriptive threshold. It does not establish statistical equivalence or guarantee that a larger verdict pool will maintain the score.
