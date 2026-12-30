# Does a larger GRPO learning rate help after one SFT epoch?

The [completed allocation comparison at 1e-4](ALLOCATION_LR.md) covers all six SFT switch points and the continued SFT control.

[Plot](../../runs/clean192/s73/sweep/e1/learning_rates/learning_rates.png) · [PDF](../../runs/clean192/s73/sweep/e1/learning_rates/learning_rates.pdf) · [Run summary](../../runs/clean192/s73/sweep/e1/learning_rates/PROGRESS.md) · [Development scores](../../runs/clean192/s73/sweep/e1/learning_rates/summary.csv) · [Compare translations](../../runs/clean192/s73/sweep/e1/learning_rates/review.html) · [Earlier diagnosis](GRPO_DIAGNOSIS.md)

**A larger GRPO learning rate recovered much of the performance we missed at 5e-6. Continued SFT still performed best at this budget.** At 1e-4, the strongest GRPO endpoint on greedy decoding, the model gained eight correct verdicts and 17 faithful translations relative to its one-epoch SFT start. It finished six verdicts and eight faithful translations behind continued SFT. Even the checkpoint after two SFT epochs scored higher while using 29.4% of the target compute.

![Greedy development scores and changes in sampled Z3 and verdict success](../../runs/clean192/s73/sweep/e1/learning_rates/learning_rates.png)

## Greedy development results

Counts are out of 96. All GRPO rows include the same starting SFT epoch. The one- and two-epoch checkpoints are lower-cost points on the saved SFT training path.

| Policy | FLOPs (10¹⁵) | Correct verdict | Faithful | Qualified | Z3 pass | Texts changed from start |
|---|---:|---:|---:|---:|---:|---:|
| One SFT epoch | 0.7065 | 74 | 47 | 4 | 44 | 0 |
| + GRPO 5e-6 | 4.8158 | 73 | 47 | 4 | 43 | 7 |
| + GRPO 2e-5 | 4.8066 | 75 | 50 | 4 | 47 | 14 |
| + GRPO 5e-5 | 4.8097 | 81 | 60 | 4 | 56 | 31 |
| + GRPO 1e-4 | 4.8230 | 82 | 64 | 8 | 61 | 44 |
| Continued SFT | 4.8023 | 88 | 72 | 7 | 67 | 54 |
| Two SFT epochs | 1.4129 | 88 | 70 | 7 | 64 | 53 |

The greedy difference between 1e-4 and 5e-5 was small. Moving to 1e-4 added two correct verdicts and lost one. It added five faithful translations and lost one. The paired intervals for the net gains included zero. Against 5e-6, 1e-4 gained 9.4 percentage points of verdict accuracy (95% interval 2.1 to 16.7) and 17.7 points of faithfulness (10.4 to 26.0). These results support increasing the rate from 5e-6 in this setting. They leave the best rate uncertain. [Paired greedy comparisons](../../runs/clean192/s73/sweep/e1/learning_rates/greedy_contrasts.csv)

### Where were the improvements?

Each cell gives correct verdicts / faithful translations / Z3 passes, out of 32. [Dataset results](../../runs/clean192/s73/sweep/e1/learning_rates/greedy.csv)

| Policy | ProverQA | ProofWriter | ProntoQA |
|---|---:|---:|---:|
| One SFT epoch | 19 / 6 / 4 | 29 / 18 / 17 | 26 / 23 / 23 |
| + GRPO 5e-6 | 18 / 6 / 3 | 29 / 18 / 17 | 26 / 23 / 23 |
| + GRPO 2e-5 | 19 / 6 / 5 | 30 / 21 / 19 | 26 / 23 / 23 |
| + GRPO 5e-5 | 18 / 7 / 5 | 32 / 23 / 21 | 31 / 30 / 30 |
| + GRPO 1e-4 | 20 / 9 / 7 | 31 / 26 / 25 | 31 / 29 / 29 |
| Continued SFT | 24 / 12 / 7 | 32 / 28 / 28 | 32 / 32 / 32 |
| Two SFT epochs | 24 / 11 / 5 | 32 / 27 / 27 | 32 / 32 / 32 |

ProofWriter and ProntoQA account for 14 of the 17 net gains in faithful translation at 1e-4. On ProverQA, the model got three more translations right and one more verdict right than the one-epoch start. ProverQA accounts for four of the six verdicts separating this run from continued SFT.

**The verdict alone missed most translation repairs.** At 1e-4, 19 development translations became faithful and two lost faithfulness. Twelve of the 19 repairs already had a correct verdict and kept it. Both regressions also kept their correct verdict. For example, in ProverQA medium 430 the initial translation repeated a fact about Natalie and omitted Shane's creative talent. GRPO restored the correct subject. In ProntoQA validation 194, the model dropped the rule that wumpuses are unkind. Neither change altered the solver's answer. These are comparisons of outputs under gold-FOL supervision. The experiment does not measure the effect of training with verdicts alone. [Changes by question](../../runs/clean192/s73/sweep/e1/learning_rates/changes.csv)

## Did the optimizer have a usable signal?

| Initial GRPO rate | Visits / unique questions | Mixed groups | Updates | Adapter change | Train NLL | Dev NLL |
|---|---:|---:|---:|---:|---:|---:|
| One SFT epoch | — | — | — | — | 0.02311 | 0.02692 |
| 5e-6 | 189 / 189 | 77 | 16 | 0.0847 | 0.02297 | 0.02681 |
| 2e-5 | 198 / 192 | 77 | 18 | 0.3347 | 0.02215 | 0.02603 |
| 5e-5 | 186 / 186 | 79 | 16 | 0.7664 | 0.02112 | 0.02471 |
| 1e-4 | 216 / 192 | 73 | 20 | 1.4127 | 0.02118 | 0.02555 |
| Two SFT epochs | — | — | — | — | 0.01127 | 0.01912 |

The clearest comparison is 5e-6 versus 5e-5. Both had 16 updates and nearly the same number of mixed groups. At 5e-5, parameter movement was about nine times larger, and the model scored eight more correct verdicts and 13 more faithful translations. The earlier small gain is consistent with a learning rate that was too low for this short GRPO stage. The 1e-4 run also fit more updates in the budget, so its advantage cannot be attributed to the size of an individual update alone.

Adapter change is the Frobenius norm of the scaled LoRA weight update across 196 projections before BF16 rounding. Negative log-likelihood (NLL) measures cleaned gold-formula tokens only, in nats per token. The 5e-5 endpoint had the lowest dev NLL among the GRPO runs. Greedy counts favored 1e-4.

All four runs produced the same first 96 training rollouts before the first update. The audits reproduced all 3,156 training rewards, checked the 2,775 parseable outputs with a second implementation, and verified the advantage groups, checkpoint hashes and compute. Each GRPO policy finished within 0.5% of the target. [Baseline](../../runs/clean192/s73/sweep/e1/learning_rates/audit_5e-6.json) · [2e-5](../../runs/clean192/s73/sweep/e1/learning_rates/audit_2e-5.json) · [5e-5](../../runs/clean192/s73/sweep/e1/learning_rates/audit_5e-5.json) · [1e-4](../../runs/clean192/s73/sweep/e1/learning_rates/audit_1e-4.json)

## Did the reward improvement transfer?

Across eight new samples per question, the 1e-4 policy passed Z3 on **426 of 768 development draws**, up from 273. The increase was similar on training questions (+19.47 points) and development questions (+19.92). The estimated training gain minus development gain was −0.46 points, with a 95% interval of −7.10 to +6.18. The gap in **levels** remained substantial. Training started 11.59 points ahead and finished 11.13 points ahead.

Each percentage below uses all 1,536 training draws or all 768 development draws. Brackets give the paired 95% interval for the change from one SFT epoch, in percentage points. [Sample results by dataset and group](../../runs/clean192/s73/sweep/e1/learning_rates/sampled.csv) · [Direct rate comparisons](../../runs/clean192/s73/sweep/e1/learning_rates/contrasts.csv)

| Policy | Train Z3 | Dev Z3 | Dev Z3 gain [95% interval] | Dev correct verdict | Dev verdict gain [95% interval] |
|---|---:|---:|---:|---:|---:|
| One SFT epoch | 47.14% | 35.55% | — | 67.45% | — |
| + GRPO 5e-6 | 48.05% | 36.20% | +0.65 [−0.13, +1.56] | 66.67% | −0.78 [−1.82, +0.26] |
| + GRPO 2e-5 | 52.86% | 38.15% | +2.60 [+1.43, +3.78] | 68.10% | +0.65 [−1.04, +2.47] |
| + GRPO 5e-5 | 61.46% | 48.70% | +13.15 [+9.38, +17.19] | 75.78% | +8.33 [+4.69, +12.24] |
| + GRPO 1e-4 | 66.60% | 55.47% | +19.92 [+14.19, +25.65] | 79.04% | +11.59 [+7.29, +16.02] |

The paired difference between 1e-4 and 5e-5 was clearer under sampling. The 1e-4 policy passed Z3 on 52 additional development draws, a gain of 6.77 points (2.47 to 10.81). It got 25 additional verdicts right, a gain of 3.26 points (0.39 to 6.25). The SFT-only controls have greedy evaluations here. We did not collect eight-draw samples for those controls.

On ProverQA, development Z3 passes rose from 20 to 38 out of 256. ProofWriter improved from 99 to 178 and ProntoQA from 154 to 210. All three sets contributed to the improvement, with ProofWriter contributing 79 of the 153 additional passes.

The paired evaluation covers 11,520 sampled outputs from the starting model and four GRPO policies, counting the shared starting outputs once. We verified the saved token sequences and replayed every reward. An independent implementation checked 10,092 parseable outputs. The remaining 1,428 failed validation and scored zero. [5e-6](../../runs/clean192/s73/sweep/e1/learning_rates/paired_5e-6.csv) · [2e-5](../../runs/clean192/s73/sweep/e1/learning_rates/paired_2e-5.csv) · [5e-5](../../runs/clean192/s73/sweep/e1/learning_rates/paired_5e-5.csv) · [1e-4](../../runs/clean192/s73/sweep/e1/learning_rates/paired_1e-4.csv)

## What was held fixed?

All four GRPO runs started from the same [one-epoch SFT adapter](../../runs/clean192/s73/initial/step0032/recipe.json) for Qwen3-1.7B, seed 73. Its 32 updates used batches of six and a starting learning rate of 1.6e-4. Every training question had a cleaned gold formalization. The 192 training questions comprised 64 each from ProverQA, ProofWriter and ProntoQA. Every policy saw all of them in SFT. The GRPO stage reused those questions. It received no verdict labels or teacher outputs.

- We reused the [5e-6 branch](GRPO_DIAGNOSIS.md) and trained 2e-5, 5e-5 and 1e-4 independently. Each branch merged the common SFT adapter and then initialized a fresh rank-16 LoRA adapter and AdamW state. Learning rates decayed linearly toward 20% of their initial value as the estimated GRPO compute budget was spent.
- GRPO sampled four translations per question at temperature 0.8 with a limit of 768 new tokens. Each valid output earned one point if every premise in order and the query were separately equivalent to their gold counterparts under the [naming policy](../../supervision/CLEAN.md) and Z3 check. All other outputs earned zero. A correct solver verdict alone earns no credit.
- Each batch held up to 24 questions. Only groups with both rewards had nonzero normalized advantages. We used two updates per informative batch with the probability ratio clipped to [0.8, 1.2]. The final adapter stayed active for evaluation.
- The shared SFT start used 0.70646 × 10¹⁵ model FLOPs. The target of 4.8 × 10¹⁵ per branch includes this cost plus rollout, old-policy scoring and training FLOPs. Output lengths and mixed groups affected cost, so final visit counts and update counts could differ. Evaluation, CPU verification and hyperparameter search costs are separate from the budget per policy. See the [design](../../runs/clean192/s73/sweep/e1/learning_rates/design.json) and [FLOP estimator](../../supervision/flops.py).

## How the evaluations work

**One greedy translation per development question.** We used 32 held-out questions per dataset and ran the task solver on the raw translations. Invalid outputs counted as failures. An AI reviewer compared each English premise and query against the generated translation using the [existing rubric](DIRECT.md#how-i-read-each-output). We reused prior readings only for the same question ID and identical text digest. Changed outputs were reviewed against the English with gold translations and scores hidden. Qualified readings are separate from faithful ones. The three new policies produced 288 greedy outputs with 147 distinct question and text pairs. Of these, 104 had prior readings and 43 required new ones. This is a single AI review, without independent human validation. [All translations and notes](../../runs/clean192/s73/sweep/e1/learning_rates/translations.csv) · [New decisions](lr_study.tsv)

**Eight sampled translations per question.** The paired evaluation holds all 192 training and 96 development questions fixed. We reused the archived one-epoch and 5e-6 samples and generated new samples from each new endpoint with the [same batch order and seeds](../../runs/clean192/s73/sweep/e1/diagnosis/design.json). The model sampled at temperature 0.8 from the full vocabulary with the same length cap. These draws are separate from the training rollouts. Every draw counts, including invalid outputs. We measured Z3 passes and solver accuracy automatically. English review applies only to the greedy outputs. The optional mixed-group breakdown always uses the 77 questions with mixed rewards in the original 5e-6 run to keep membership fixed.

**Uncertainty.** Paired 95% percentile intervals use 20,000 resamples of whole questions within each dataset. All eight draws for a question stay together. Training and development were resampled independently for the difference in gains. These are exploratory comparisons on the same development set, with no adjustment for trying multiple rates. They describe question-level variation for fixed checkpoints. They do not measure variability across training seeds. We kept the test set untouched.

## Reproduction

With the original checkpoints and the frozen diagnostic present, run these commands from the project root. The GPU runners skip completed policies. The review step requires a decision for every distinct new translation and question pair. The [saved decisions](lr_study.tsv) apply to the archived outputs.

```bash
source env.sh
python -m supervision.lr_sweep run
for rate in 5e-6 2e-5 5e-5 1e-4
do
    python -m paper.faithfulness.lr_study audit "$rate"
done
python -m paper.faithfulness.lr_study queue
python -m paper.faithfulness.lr_study greedy
python -m supervision.lr_sample run
for rate in 5e-6 2e-5 5e-5 1e-4
do
    python -m paper.faithfulness.lr_study sample "$rate"
done
python -m paper.faithfulness.lr_study compare
python -m paper.faithfulness.lr_plot
```
