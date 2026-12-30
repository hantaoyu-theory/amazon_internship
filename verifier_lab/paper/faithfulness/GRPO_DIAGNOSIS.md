# Did GRPO learn from the one-epoch SFT checkpoint?

[Diagnostic plot](../../runs/clean192/s73/sweep/e1/diagnosis/diagnosis.png) · [Pass rates and verdicts](../../runs/clean192/s73/sweep/e1/diagnosis/scores.csv) · [Paired samples](../../runs/clean192/s73/sweep/e1/diagnosis/paired_draws.csv) · [Original allocation sweep](SWEEP.md)

A [follow-up learning rate comparison](LR_SWEEP.md) tests this diagnosis at 2e-5, 5e-5 and 1e-4 while keeping the one-epoch SFT start and the target compute fixed.

**The main limitation was the size of the improvement on training questions.** GRPO gained 0.91 percentage points on its training reward. The corresponding development estimate was +0.65 points. The estimated difference between the two gains was +0.26 points, with a 95% interval of −0.78 to +1.30. The data give little support to a large training gain that disappeared at evaluation. They do leave room for a small transfer gap.

I would investigate the GRPO learning rate first. The short run produced small, inconsistent changes in the direction of the reward. We did not vary learning rate, number of updates or reward granularity in this diagnostic, so it cannot distinguish those explanations. A controlled follow-up could change just the starting learning rate while preserving the SFT checkpoint, training questions, reward, group size and total FLOP target.

![Paired Z3 pass-rate changes and gold formula loss](../../runs/clean192/s73/sweep/e1/diagnosis/diagnosis.png)

## Did new samples pass the binary Z3 check?

| Question set | Before GRPO | After GRPO | Change in percentage points | Paired 95% interval |
|---|---:|---:|---:|---:|
| Training, 192 questions | 724/1,536 (47.14%) | 738/1,536 (48.05%) | +0.91 | +0.33 to +1.56 |
| Training, 77 with mixed rewards | 327/616 (53.08%) | 336/616 (54.55%) | +1.46 | +0.32 to +2.76 |
| Development, 96 questions | 273/768 (35.55%) | 278/768 (36.20%) | +0.65 | −0.13 to +1.56 |

The mixed row is a subset of training. Across all training prompts, 18 paired draws began passing and four stopped passing. That is 15 questions with higher pass rates, three with lower rates and 174 unchanged. On development, eight questions improved and three worsened. The development interval includes zero, so a positive transfer effect is uncertain. The training pass rate already exceeded the development rate by 11.59 points **before** GRPO.

### Where did the gain come from?

Each dataset contributed 512 paired training draws and 256 paired development draws. The changes below are descriptive. The subgroups are small.

| Dataset | Training passes | Training change | Development passes | Development change |
|---|---:|---:|---:|---:|
| ProverQA | 88 → 89 | +0.20 pp | 20 → 21 | +0.39 pp |
| ProofWriter | 281 → 292 | +2.15 pp | 99 → 102 | +1.17 pp |
| ProntoQA | 355 → 357 | +0.39 pp | 154 → 155 | +0.39 pp |

ProofWriter accounted for 11 of 14 net training gains. The 58 training questions on which all four original rollouts failed remained especially difficult, with 18/464 passes before GRPO and 20/464 afterward. The original all-pass group moved from 366/432 to 369/432. Group membership reflects four draws during training and can change when we sample again.

### Did solver answers improve?

| Question set | Correct before | Correct after | Change in percentage points | Paired 95% interval |
|---|---:|---:|---:|---:|
| Training | 1,080/1,536 (70.31%) | 1,083/1,536 (70.51%) | +0.20 | −0.65 to +1.11 |
| Development | 518/768 (67.45%) | 512/768 (66.67%) | −0.78 | −1.82 to +0.26 |

The small increase in the training objective did not produce a clear improvement in verdict accuracy. The previously reported greedy development results used one deterministic output per question. Those changed from 44 to 43 Z3 passes, 74 to 73 correct verdicts and 47 to 47 faithful translations. A probability shift can alter sampling frequencies while leaving most greedy choices unchanged.

Of eight development draws that began passing Z3, **five already gave the correct verdict**. Three corrected a verdict. Of the three draws that stopped passing Z3, two lost a correct verdict. That gives just one net additional correct verdict among draws whose Z3 result changed. Among the draws that failed Z3 both times, the net change was seven fewer correct verdicts.

## How far did the optimizer move the policy?

The original GRPO branch made two updates for each of eight batches. The learning rate started at 0.000005 and reached 0.00000147 in the final batch. All eight batches had positive gradient norms and changed the adapter. We compared the same one-epoch start with the saved two-epoch SFT checkpoint to gauge how large a change these measurements can register. That second pass cost 0.7065 × 10¹⁵ estimated FLOPs, compared with 4.1093 × 10¹⁵ for the GRPO continuation. It serves as a lower-compute reference.

### Did the optimizer favor successful rollouts?

We replayed all 756 original rollouts with the saved sampling policies and seed. Every decoded text and token count matched the training trace. We used the replayed token IDs to score the 308 responses with nonzero advantages. Retokenizing saved text can yield different token sequences.

- **Immediate effect.** We scored each batch using its own sampling policy and the checkpoint after its two updates. The mean clipped GRPO objective increased for batches 1, 2 and 4 and decreased for the other five. Only 52 of 63,862 contributing token probability ratios fell outside the 0.8–1.2 range in this comparison. This measures movement after both updates. It does not measure how often gradients were clipped during training.
- **Cumulative effect.** Across the full run, 49 of the 77 mixed groups showed a shift toward passing translations. For each question, we computed the mean per-token log probability of its passing responses minus the corresponding mean for its failing responses. That margin rose by 0.00069 nats per token on average from the one-epoch model to the final GRPO policy. The model moved in the desired direction on a majority of groups, with a small average effect.

The [batch results](../../runs/clean192/s73/sweep/e1/diagnosis/optimizer.csv) distinguish the immediate comparison (`batch`) from the common initial-to-final comparison (`full`). The latter rescored the same texts with a common pair of policies. Only the former uses the actual sampling policy as the denominator for every batch. The [per-question results](../../runs/clean192/s73/sweep/e1/diagnosis/training_preferences.csv) also report the unnormalized sequence margins. These diagnostics describe the rollouts used to fit the policy. The fresh samples above measure its performance.

### Did the gold formulas become more likely?

| Gold FOL loss in nats per token | One SFT epoch | Then GRPO | Then a second SFT epoch instead |
|---|---:|---:|---:|
| Training | 0.023105 | 0.022973 | 0.011273 |
| Training, mixed groups | 0.008463 | 0.008268 | 0.001725 |
| Training, groups with four failures | 0.057465 | 0.057344 | 0.030276 |
| Development | 0.026921 | 0.026811 | 0.019122 |

Training loss fell by 0.57% during GRPO and 51.21% during the second SFT epoch. Development loss fell by 0.41% and 28.97% respectively. We measured the negative log-likelihood of gold completion tokens including EOS, at temperature 1, excluding prompt tokens. Each row divides total loss by its target token count. SFT optimizes token likelihood directly. GRPO rewards logically equivalent outputs, so these [loss curves](../../runs/clean192/s73/sweep/e1/diagnosis/gold_loss.csv) provide a separate check on movement toward the reference.

We also computed the [Frobenius norm of each weight change](../../runs/clean192/s73/sweep/e1/diagnosis/parameters.json) over 196 adapted projections. The final GRPO adapter represents a change of 0.08467. The difference between the second and first SFT adapters is 1.37582. The ratio is 6.15%. We used the scaled LoRA matrix products before any BF16 rounding. The two stages start with different optimizer states and adapter initializations. This ratio measures parameter movement and says nothing on its own about the quality of the update.

## How to read the comparison

If the model learned the training objective but had trouble generalizing, we would expect a sizable gain on fresh samples of seen questions and a smaller gain on unseen questions. If its policy barely moved, we would expect small changes on both. Measuring the difference between those gains directly is important. Finding an improvement on one split alone cannot establish a gap.

We compared the saved Qwen3-1.7B checkpoint after one SFT epoch with its GRPO continuation. They share the same merged SFT starting weights. We kept the final GRPO adapter active. The original run used seed 73 and binary Z3 rewards. No optimizer ran during the diagnostic.

### Fresh generations

- Both checkpoints saw the same 192 training and 96 development questions, with 64 and 32 per dataset respectively. We checked that IDs, contexts and world identifiers were disjoint across splits. No test questions were evaluated.
- We drew eight new translations per question independently of the original training rollouts. The model saw only the English and the original schema prompt. We reused the training sampler at temperature 0.8, full vocabulary, maximum length 768. For each batch we reset the random seed to the same value before sampling from each checkpoint. Each batch used a different seed. [Sampling plan](../../runs/clean192/s73/sweep/e1/diagnosis/design.json)
- We verified every saved token sequence against its decoded text, replayed all 4,608 binary rewards and checked 3,879 parseable samples against an independent grounding implementation. The remaining 729 failed validation and received zero.
- A pass required every ordered premise and the query to be logically equivalent to the corresponding gold expression after the same naming cleanup used in training. Invalid generations counted as failures. The denominator includes **every draw**. Finding one valid translation among eight does not make the other seven correct.
- We also ran the task solver on the raw translation and compared the verdict with the one obtained from the gold formulas. This is a separate diagnostic. A correct verdict can come from an erroneous translation. The sampled outputs were scored automatically. The English faithfulness ratings in the [original comparison](SWEEP.md) concern the greedy outputs.
- For each question we subtracted its two pass fractions. We estimated 95% percentile intervals by resampling questions 20,000 times within each dataset, retaining all eight paired draws. Training and development questions were resampled independently for their difference. Intervals describe variation across questions and sampled outputs with the checkpoints fixed. They do not capture variation across training seeds.

### Which training prompts were informative?

The GRPO run visited 189 distinct training questions. Of those, 77 had both a passing and a failing rollout in their original group of four. All four passed on 54 questions and all four failed on 58. Three questions only appeared during SFT. We defined these groups from the original logs before scoring the new samples. In particular, the mixed subset never uses the new samples to decide membership.

### Reproduction

Run from the project root with the saved adapters and data present. The sampling, likelihood and replay commands use the GPU for inference. The other commands read the logged files on the CPU. The working directory is [diagnosis](../../runs/clean192/s73/sweep/e1/diagnosis/).

```bash
source env.sh
python -m supervision.frozen_grpo
python -m paper.faithfulness.grpo_diagnosis
python -m supervision.frozen_measures weights
python -m supervision.frozen_measures probe
python -m paper.faithfulness.grpo_movement gold
python -m supervision.frozen_replay
python -m paper.faithfulness.grpo_movement replay
python -m paper.faithfulness.grpo_plot
```
