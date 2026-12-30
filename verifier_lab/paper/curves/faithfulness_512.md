# How to read the ProverQA faithfulness plot

Each marker in [the plot](faithfulness_512.png) is **100 × the number of fully faithful translations divided by 150**. Qwen3-1.7B generates one greedy translation for each development question. Every question counts once, regardless of the number of premises or whether the solver gets the answer right.

| AI review of the premises and query together | Score | What qualifies |
|---|---:|---|
| Faithful | 1 | All claims keep their meaning and their links to one another. Consistent renaming and equivalent rewrites are fine. |
| Qualified | 0 | A material ambiguity remains or an extra assumption is required. An example is an unmarked “either … or” whose exclusivity is unclear. |
| Error | 0 | A claim is missing, altered or unsupported, a link is broken, or the translation cannot be parsed. One error suffices, even if it has no effect on the answer. |

The AI review compares the generated FOL with the original English. Reference formulas help locate changes. We check who the claims concern, the predicates and arguments, negation, logical connectives, quantifier scope and the query. The solver independently supplies the [verdict accuracy](accuracy_512.png). During GRPO the reward uses only that verdict.

## 512 gold translations, end of SFT, seed 73

| Translation rating | Correct verdict | Other verdict | All |
|---|---:|---:|---:|
| Faithful | 81 | 2 | 83 |
| Qualified | 29 | 9 | 38 |
| Error | 10 | 19 | 29 |
| All | 120 | 30 | 150 |

Strict faithfulness is **83/150 = 55.3%**, verdict accuracy is **120/150 = 80.0%**, and **81/150 = 54.0%** satisfy both on the same question. Counting every qualified reading as acceptable would raise the first score to 121/150 (80.7%). This is a sensitivity check. The main curve uses the strict definition.

**Example 133, ProverQA hard 74.** Premise 5 uses `strong(Twinkle)` for “If Twinkle is strong …”. Premise 6 renders “Twinkle has strength” as `have_strength(Twinkle)`. Nothing connects the two predicates, so the fact alone cannot activate the rule. The solver still gives the dataset answer, Unknown. This counts in the 10 correct verdicts with a clear translation error.

**Example 5, ProverQA easy 69.** The model chooses inclusive OR for an unqualified “either … or”. A later premise rules out one option. The two readings yield the same answer, but the choice is still ambiguous. This counts among the 29 correct verdicts with a qualified translation.

## How to audit a point

The same scoring rules and checkpoints apply to the other baselines. See the [128-gold accuracy](accuracy_128.png) and [faithfulness](faithfulness_128.png) plots, and the [256-gold accuracy](accuracy_256.png) and [faithfulness](faithfulness_256.png) plots.

The [per-question file](../../runs/substitution_fixed/stages_translations.csv) contains the English, raw output, prediction, answer, review method and reasoning for each rating. Filter `path` to `runs/substitution_fixed/s73/n512/sft` for the example table. Filter `position` to 133 for Twinkle. The [checkpoint file](../../runs/substitution_fixed/stages_points.csv) lists the counts and actual compute fraction for every plotted point. Shared starts appear in multiple curves.

There are 43 distinct checkpoints including the base model. Their 6,450 outputs contain 3,949 distinct question–output pairs. At the 512-gold endpoint, 36 judgments were recorded directly in this study and 114 used previously reviewed identical outputs for the same question. Across the full grid, the [review code](../faithfulness/substitution.py) also reuses unambiguous ratings after limited predicate inflection cleanup, reordering premises or commutative operands, and removing duplicates. A [previously checked error](../faithfulness/substitution_read.py) in the same clause or a clearly missing universal rule can establish a failure. The review has no independent human validation. Small differences in the strict score can depend on judgment calls.

[Review criteria](../faithfulness/DIRECT.md) · [Training protocol](../../supervision/SUBSTITUTION_FIXED.md) · [All runs](../../runs/substitution_fixed/PROGRESS.md)
