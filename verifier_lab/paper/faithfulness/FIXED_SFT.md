# How much gold FOL is enough at fixed training compute?

[Scaling plot](../../runs/fixed_sft/s73/scaling.png) · [PDF](../../runs/fixed_sft/s73/scaling.pdf) · [Results](../../runs/fixed_sft/s73/comparison.csv) · [Paired comparisons](../../runs/fixed_sft/s73/pairs.csv) · [Training logs by model](../../runs/fixed_sft/s73/training.csv) · [Inspect examples](../../runs/fixed_sft/s73/review.html)

**At the same total compute, 32 gold translations came close to 128 on both controlled-language datasets.** ProofWriter went from 145 to 146 faithful translations and ProntoQA from 141 to 146. ProntoQA peaked at 64 in this run. ProverQA remained harder. The earlier 32-to-128 verdict gap fell from 31 questions to eight and the faithfulness gap fell from 23 to four.

We matched total training FLOPs to within 0.07% of the target. To give the smaller runs more optimizer steps at that budget we also reduced their batch sizes. These results compare allocations of a fixed compute budget. They cannot isolate the effect of label count from the effect of changing batch size and update frequency.

![Accuracy and faithfulness by dataset at fixed training compute](../../runs/fixed_sft/s73/scaling.png)

## Final checkpoint results

Counts are out of 150 development questions per row. The three English grades are mutually exclusive. “Hidden errors” counts clear translation errors with a correct verdict. “Valid” counts any True, False or Unknown output. The [full table](../../runs/fixed_sft/s73/comparison.csv) includes the previous 32-question subset and the difficulty breakdown for ProverQA.

| Dataset | Train | Correct | Faithful | Qualified | Errors | Hidden errors | Valid | Z3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ProverQA | 32 | 107 | 54 | 20 | 76 | 37 | 130 | 37 |
| ProverQA | 64 | 105 | 60 | 23 | 67 | 29 | 124 | 44 |
| ProverQA | 128 | 115 | 58 | 29 | 63 | 32 | 141 | 44 |
| ProofWriter | 32 | 149 | 145 | 0 | 5 | 4 | 149 | 145 |
| ProofWriter | 64 | 148 | 147 | 0 | 3 | 2 | 148 | 146 |
| ProofWriter | 128 | 149 | 146 | 0 | 4 | 3 | 150 | 146 |
| ProntoQA | 32 | 145 | 141 | 0 | 9 | 4 | 149 | 141 |
| ProntoQA | 64 | 150 | 149 | 0 | 1 | 1 | 150 | 149 |
| ProntoQA | 128 | 147 | 146 | 0 | 4 | 1 | 150 | 146 |

## What changed when the compute budget was equalized?

The earlier 32- and 64-example runs received 0.8 and 1.6 × 10¹⁵ FLOPs, respectively. The new runs received 3.2 × 10¹⁵. Entries show the old and new counts on identical questions. Differences are in percentage points.

| Dataset | Train | Correct | Faithful | Δ verdict | Δ faithful |
|---|---:|---:|---:|---:|---:|
| ProverQA | 32 | 84 → 107 | 35 → 54 | +15.3 | +12.7 |
| ProverQA | 64 | 103 → 105 | 52 → 60 | +1.3 | +5.3 |
| ProofWriter | 32 | 134 → 149 | 116 → 145 | +10.0 | +19.3 |
| ProofWriter | 64 | 143 → 148 | 131 → 147 | +3.3 | +10.7 |
| ProntoQA | 32 | 142 → 145 | 124 → 141 | +2.0 | +11.3 |
| ProntoQA | 64 | 148 → 150 | 146 → 149 | +1.3 | +2.0 |

These [paired comparisons](../../runs/fixed_sft/s73/schedules.csv) reflect changes in training time measured in FLOPs, repetitions, batch sizes and optimizer schedules together. They describe how well these recipes use the same unique data.

## Moving from 32 to 128 labels at the fixed budget

A gain means success at 128 after failure at 32. A loss is the reverse. The change and interval are in percentage points.

| Dataset | Metric | Gains | Losses | Change | 95% interval |
|---|---|---:|---:|---:|---:|
| ProverQA | Verdict | 16 | 8 | +5.3 | [-0.7, +12.0] |
| ProverQA | Faithful | 12 | 8 | +2.7 | [-3.3, +8.7] |
| ProofWriter | Verdict | 1 | 1 | 0.0 | [-2.0, +2.0] |
| ProofWriter | Faithful | 5 | 4 | +0.7 | [-3.3, +4.7] |
| ProntoQA | Verdict | 4 | 2 | +1.3 | [-2.0, +4.7] |
| ProntoQA | Faithful | 7 | 2 | +3.3 | [-0.7, +7.3] |

Intervals use 20,000 paired question bootstrap replicates, stratified on easy, medium and hard for ProverQA. They reflect development question variability only. These are exploratory comparisons at seed 73. A small observed gap cannot establish that the label budgets are equivalent.

ProverQA at 64 returned fewer valid verdicts than at 32 or 128, yet had the highest measured strict faithfulness. The 64-versus-128 difference is two faithful translations. The paired 95% interval for the 64-to-128 change spans −7.3 to +4.7 percentage points. On the 50 hard questions the 32-, 64- and 128-example models produced 3, 7 and 6 strictly faithful translations and 26, 27 and 31 correct verdicts. The 128-example model had 32 correct verdicts despite an error somewhere in the translation across all difficulties.

In contrast, for ProntoQA the improvement from 32 to 64 included nine newly faithful translations and one regression. The net 5.3-point improvement has a paired interval of +1.3 to +9.3 points. The later drop from 64 to 128 involves just three fewer faithful answers.

## What the comparison holds fixed

Each model gets **3.2 × 10¹⁵ estimated training FLOPs in total**, including both SFT stages. This matches the 128-question runs of the [earlier experiment](SOLO.md). Reusing those three final checkpoints and predictions preserved their results exactly. We trained the six smaller models from the same Qwen3-1.7B base, with the final FLOP budget and update count set before training. We never continued from a smaller run whose learning rate had already decayed.

One update means one AdamW step. An epoch is the number of question presentations divided by the number of unique training questions. The update ratios **4:2:1** apply both to the whole run and to each stage. The first phase always processes 384 examples including repeats, so it trains for 12, 6 and 3 epochs, respectively. The continuation uses the remaining budget, rounded to the nearest whole example in a seeded shuffle. Longer examples cost more, so ratios between epoch counts are approximate.

| Dataset | Training questions | Initial updates | Continued updates | Total updates | Mean initial batch | Mean continued batch | Total epochs | Model FLOPs (10¹⁵) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ProverQA | 32 | 264 | 108 | 372 | 1.45 | 5.52 | 30.625 | 3.19800 |
| ProverQA | 64 | 132 | 54 | 186 | 2.91 | 11.09 | 15.359 | 3.20218 |
| ProverQA | 128 | 66 | 27 | 93 | 5.82 | 21.33 | 7.500 | 3.19938 |
| ProofWriter | 32 | 264 | 108 | 372 | 1.45 | 5.48 | 30.500 | 3.19952 |
| ProofWriter | 64 | 132 | 54 | 186 | 2.91 | 10.93 | 15.219 | 3.20039 |
| ProofWriter | 128 | 66 | 27 | 93 | 5.82 | 21.00 | 7.430 | 3.20065 |
| ProntoQA | 32 | 264 | 60 | 324 | 1.45 | 5.47 | 22.250 | 3.20215 |
| ProntoQA | 64 | 132 | 30 | 162 | 2.91 | 10.90 | 11.109 | 3.19790 |
| ProntoQA | 128 | 66 | 15 | 81 | 5.82 | 21.80 | 5.555 | 3.19820 |

The [design](../../runs/fixed_sft/s73/design.json) records the batch lengths and training IDs. Within a dataset the sets are nested, with one question per context and identical IDs to the earlier runs. Each example contributes only the cleaned reference premises, query and end token to the loss. Prompts are masked. There are no verdict labels, rollouts, rewards or teachers in training. The two phases use rank-16 LoRA with starting rates of 1.6 × 10⁻⁴ and 6 × 10⁻⁵. Each rate decays linearly toward 20% of the start value. The first adapter is merged before fitting a fresh continuation adapter. All final evaluations keep the continuation adapter active.

The [FLOP estimate](../../supervision/flops.py) uses the unpadded token counts and linear layers of the model and adapters. It excludes optimizer bookkeeping, evaluation, padding and wall time. The audits verify sample order, token cost for every batch, learning-rate schedules for new runs, adapter hashes and final scores. The training CSV averages the online per-example losses over full passes. These numbers show how closely the models fit their training examples. They cannot establish which checkpoint generalizes best.

## Evaluation

Each model generated one greedy translation on each of the same 150 development questions within its dataset. These include the original 32 questions. The 300 reserved test questions per dataset were untouched. Only the final checkpoints were evaluated, with no selection over epochs.

**Verdict accuracy** uses the raw generated FOL and the dataset solver. Invalid or inconsistent outputs count as wrong. **Faithfulness** requires the full translation to preserve every premise and the query, even when changing a premise leaves the verdict unchanged. We accepted consistent aliases and equivalent rewrites. **Qualified** means accepting the translation would require a material assumption about the domain, a synonym or an ambiguous connective. These are excluded from strict faithfulness and reported separately from errors. [Scoring conventions](DIRECT.md)

The [prediction file](../../runs/fixed_sft/s73/translations.csv) includes each original English problem, generated formulas, the English judgment with its source, and the result of a separate Z3 check of ordered logical equivalence against the cleaned FOL. Z3 requires compatible vocabulary and alignment. It is a check against the reference, which can itself disagree with the English. All official verdicts were left unchanged.

All 1,350 translations were checked, covering 685 distinct question–output pairs. For ProverQA the AI review compares the English against generated logic, with changes checked against previous readings where possible. One clear change of meaning is enough for an error. For ProofWriter and ProntoQA a [controlled English parser](solo_templates.py) checks each premise and the query, with discrepancies sent to AI review. Across the three datasets, 695 outputs matched the grammar, 467 reused a previous AI judgment for identical question, English and output text, and 188 were covered by 178 new AI readings. The grades have no independent human validation.

### Why a faithful translation can miss the verdict

- ProverQA hard 487 and hard 150 have the [reference differences documented earlier](SOLO.md#reference-checks). In medium 354, the reference equates general expertise with expertise in archaeology. In medium 175, it uses one predicate for both retraining and adapting skills and retooling and updating skills. The student preserved the distinctions in the English. Treating either as a synonymous pair would require an additional assumption.
- At 64 examples, ProofWriter RelNoneg-OWA-D5-90 Q9 included an unused universal quantifier around premise 12. It leaves the truth conditions unchanged over a nonempty domain, so the translation was counted as faithful. The solver rejects unused variables. Removing just that quantifier in a diagnostic copy returns the correct verdict. If an executable output is required as well as semantic faithfulness, the count is 146/150 instead of 147/150.

### Did the models fit the training examples?

All six newly trained models completed between 162 and 372 updates. The highest mean online training loss over their last complete continuation epoch was 0.000109 nats per target token, rounded up. In the reused 128-example runs it was 0.0109 on ProverQA and below 0.000012 on both other datasets. The small runs fit their examples closely. A single final development evaluation per run does not establish convergence or rule out overfitting.

## Reproducing the study

Run these commands from the project root with the earlier [separate SFT study](SOLO.md), cleaned data and local model in place.

```bash
source env.sh
python -m supervision.fixed_sft run
python -m paper.faithfulness.solo --fixed --refresh --final
python -m paper.faithfulness.solo_report --fixed
```

The runner validates completed experiments before reuse. The scorer requires a judgment for each distinct output. If a new generation differs in another environment, first omit `--final` to export only the unread cases to `pending.json`. The [review file](fixed_sft.tsv) identifies each judgment by question ID and the SHA-256 digest of its exact generation.
