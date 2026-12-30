# When does more post-training help?

[Interactive curves](index.html) · [Eight-page PDF](learning_curves.pdf) · [Measurement protocol](PROTOCOL.md)

**On ProverQA with 768 training questions, OPD peaked partway through its continuation.** Its best observed verdict score was 27/32 at 40% and 60% of batches, compared with 25/32 at the shared start and 23/32 at the end. At 192 questions, OPD finished with slightly lower gold FOL loss than it started with and the same verdict accuracy. The two budgets give different answers to the question of whether training longer looks promising.

![Development loss for the three datasets and their average at both training sizes](development_loss.png)

[192 training questions](development_loss_192.png) · [768 training questions](development_loss_768.png) · [Loss overview PDF](development_loss.pdf)

The rightmost column gives equal weight to each dataset, with 32 questions per dataset. ProverQA has much higher absolute loss, so it accounts for most of the average. At 768 questions, OPD reached its lowest average loss of 0.02312 at 40.5% of continuation steps and ended at 0.03073. At 192 questions, the lowest measured OPD average was 0.03498 at the end.

Each curve starts at the **same saved three-epoch SFT checkpoint** within a training size. The horizontal coordinate divides completed batches by the total in that run’s continuation. The viewer also offers percentage of optimizer steps and estimated model FLOPs. The original runs had no intermediate adapters and only logged aggregate losses. All trajectories here are instrumented repeats at the same seed. The original final checkpoints remain the endpoints for the original comparison.

## ProverQA development results

Each row lists the actual percentage of continuation batch steps at each greedy evaluation and the number of correct verdicts out of 32, in order. Loss is mean gold FOL negative log-likelihood in nats per token. The last column shows the original run separately.

| Training questions | Continuation | Measured progress (%) | Correct verdicts | Loss, start → end | Original final correct |
|---|---|---|---|---|---|
| 192 | SFT | 0, 19, 39, 58, 77, 100 | 24, 24, 25, 25, 25, 25 | 0.10435 → 0.11566 | 25 |
| 192 | RL | 0, 20, 40, 50, 80, 100 | 24, 24, 25, 23, 24, 25 | 0.10435 → 0.10471 | 23 |
| 192 | OPD | 0, 18, 36, 64, 82, 100 | 24, 24, 23, 25, 25, 24 | 0.10435 → 0.10097 | 24 |
| 768 | SFT | 0, 20, 40, 60, 80, 100 | 25, 26, 24, 27, 26, 26 | 0.07173 → 0.09121 | 27 |
| 768 | RL | 0, 19, 40, 60, 81, 100 | 25, 25, 25, 25, 25, 24 | 0.07173 → 0.07177 | 25 |
| 768 | OPD | 0, 19, 40, 60, 81, 100 | 25, 25, 27, 27, 24, 23 | 0.07173 → 0.08427 | 24 |

All 30 greedy checks scored 32/32 on ProntoQA. ProofWriter scored 32/32 at 29 checks and 31/32 on the 768-question OPD run at 81%. The viewer shows the smaller changes in likelihood and structural match on these datasets.

### OPD learned to match the teacher as development performance declined

In the larger run, ProverQA training KL on the 77 revisited questions fell from 0.626 on first exposure to 0.415 on second exposure. The student sampled new prefixes on each visit. On the fixed development set, gold FOL loss reached its minimum of 0.06840 at batch 17/42, then rose to 0.08427 at the end. That checkpoint used 40.5% of batches and 40.7% of continuation FLOPs. Both question-weighted and token-pooled loss reached their minimum there. Over the last fifth alone, all 32 questions had higher reference loss by the end.

Comparing the 40% and final checkpoints, 29/32 questions had higher reference loss, four verdicts regressed and none improved. I inspected all four regressions. These concrete failures help explain why a falling teacher KL can accompany lower solver accuracy.

| ProverQA ID | What changed by the last checkpoint |
|---|---|
| easy 157 | The model asserted the query as an extra premise. The correct verdict Unknown became True. |
| easy 265 | English sentences appeared in the formula block. The parser rejected the output. |
| hard 147 | A universal rule put the implication outside the required parentheses and changed a conjunction to an exclusive disjunction. The parser rejected it. |
| medium 59 | A universal rule put the implication outside its scope parentheses. The parser rejected it. |

### The original OPD rollouts also lost validity

The original logs support a separate check that needs no retraining. At 768 questions, compare the first and second sampled translations of each revisited training question. The same questions appear on both sides of each row. The set of revisited prompts can differ between runs because FLOPs per rollout vary.

| Run | Questions seen twice | Correct on first → second visit | Invalid on first → second visit | Second-visit invalids at length cap |
|---|---|---|---|---|
| Original | 228 | 210 → 121 | 9 → 89 | 2 of 89 |
| Repeat | 231 | 210 → 122 | 10 → 91 | 1 of 91 |

In the repeat, invalid outputs on the second visit were split across ProverQA (38), ProofWriter (36) and ProntoQA (17). At 192 questions, the repeat had zero invalids on either visit among 69 repeated questions. These observations concern single samples at temperature 0.8 on training questions. They are distinct from greedy development accuracy. A student can retain a strong top prediction while producing worse samples.

The observed best development checkpoint is a diagnostic. Choosing it after seeing the curve gives an optimistic estimate. A separate early-stopping experiment could use a predeclared rule and fresh seeds, keeping final-checkpoint comparisons at the matched budget.

### RL received sparse feedback

| Questions | Groups with mixed rewards on ProverQA | ProofWriter | ProntoQA | Total mixed | Batches with an update |
|---|---|---|---|---|---|
| 192 | 23/80 | 2/80 | 0/80 | 25/240 | 10/10 |
| 768 | 63/333 | 0/333 | 1/333 | 64/999 | 33/42 |

Only mixed groups contribute gradients under binary group-relative rewards. With 768 questions, 31/504 groups were mixed in the first half of batches and 33/495 in the second. The signal stayed sparse throughout. The ProverQA loss stayed close to its starting value at both budgets. The observed trajectories give little evidence for a steady late improvement. They cannot establish what a longer run would do. A useful efficiency experiment would test allocating the next rollout to questions with variable training rewards while maintaining the same question pool and total model FLOPs.

### SFT kept fitting the training references

On revisited ProverQA training questions, average SFT loss fell from 0.0300 to 0.0173 at 192 and from 0.0154 to 0.0064 at 768. Development reference loss rose in both. Reference-string likelihood can drop when an equivalent formula uses different symbols. Greedy verdict accuracy can also hide translation errors. These curves do not measure direct English fidelity.

## Accounting and limitations

| Questions | Continuation | Batches | Optimizer updates | Question visits | Total model FLOPs (10¹⁵) |
|---|---|---|---|---|---|
| 192 | SFT | 31 | 31 | 723 | 4.802 |
| 192 | RL | 10 | 20 | 240 | 4.850 |
| 192 | OPD | 11 | 11 | 261 | 4.787 |
| 768 | SFT | 115 | 115 | 2,754 | 19.206 |
| 768 | RL | 42 | 66 | 999 | 19.197 |
| 768 | OPD | 42 | 42 | 999 | 19.198 |

Visits and update counts cover only the continuation. FLOP totals include the shared SFT cost. We checked that every method visited the same set of training IDs. The 768-question OPD and RL repeats used accelerated incremental decoding for sampled training rollouts. Every development evaluation used the original greedy decoding method. Numerical and sampling differences are possible. For example, the 192-question RL repeat ended two ProverQA verdicts above the original run. One question is 3.125 percentage points on this small panel. This is a one-seed development study. The test data remain untouched.

[Development measurements](development.csv) · [Training measurements](training.csv) · [Paired changes and bootstrap intervals](paired_development.csv) · [First and last visits to repeated prompts](revisited_training.csv) · [Revisited OPD rollouts](revisited_rollouts.csv)
