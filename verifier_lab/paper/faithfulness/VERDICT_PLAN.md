# Can verdict feedback replace gold-formula checks after SFT?

The [completed comparison](VERDICT.md) reports all six runs and the shared SFT control. The plan below records the design before verdict-reward training.

The comparison asks what the GRPO stage gains from checking the full translation when the student has already seen all 192 gold formulas in SFT. It holds the number of richly labeled training questions fixed. A separate experiment would be needed to measure savings from collecting fewer gold formulas.

## Proposed comparison

Start each GRPO branch independently from its saved SFT checkpoint. Compare it to the [gold-FOL GRPO run](ALLOCATION_LR.md) at the same switch point and initial learning rate. The seventh allocation is the shared continued-SFT control. Its full training budget is already spent.

Each score below gives correct solver verdicts / faithful translations / Z3 passes out of 96 development questions. The SFT checkpoint columns describe cheaper intermediate models. These baseline results were available before the verdict runs.

| SFT epochs | SFT / GRPO target (%) | Before GRPO | Gold-FOL GRPO at 1e-4 | Correct verdicts with a clear translation error before GRPO |
|---|---:|---:|---:|---:|
| 1 | 14.7 / 85.3 | 74 / 47 / 44 | 82 / 64 / 61 | 23 of 74 |
| 2 | 29.4 / 70.6 | 88 / 70 / 64 | 84 / 69 / 68 | 12 of 88 |
| 3 | 44.2 / 55.8 | 89 / 72 / 66 | 88 / 74 / 70 | 11 of 89 |
| 4 | 58.9 / 41.1 | 88 / 71 / 67 | 86 / 69 / 66 | 11 of 88 |
| 5 | 73.6 / 26.4 | 88 / 73 / 69 | 88 / 72 / 70 | 9 of 88 |
| 6 | 88.3 / 11.7 | 88 / 72 / 66 | 89 / 73 / 70 | 10 of 88 |
| Continued SFT | 100 / 0 | 88 / 72 / 67 | — | 10 of 88 |

[Original checkpoint results](../../runs/clean192/s73/sweep/lr_1e-4/checkpoints.csv) · [Allocation and cost records](../../runs/clean192/s73/sweep/allocations_by_lr.csv)

## Reward

The model generates one FOL translation, including the query. Run the same dataset solver used for verdict accuracy on that raw output. Award 1 exactly when the result equals the stored source verdict for this question. Award 0 for any other result, including invalid or inconsistent formalizations. Unknown earns 1 only when Unknown is the source verdict. Use no format bonus, gold-FOL filter, teacher, or extra labels in the GRPO update. The model prompt contains only the source text and the shared task instructions.

The training pool contains 64 questions each from ProverQA, ProofWriter and ProntoQA. The verdict counts are 72 True, 74 False and 46 Unknown. These are the same questions as in the original SFT stage.

## Measurements

- Match Qwen3-1.7B, seed 73, question order, initial GRPO rate 1e-4 with the same decay, group size four, temperature 0.8, generation limit 768, optimizer and 4.8 × 10¹⁵ estimated model FLOPs including SFT. Report realized FLOPs, visits, mixed groups and updates. Different rewards can change how often an update is possible.
- Check that the first 96 rollout texts match their same-start gold-FOL branch before the first policy update. Compare both binary rewards on those shared rollouts offline. Later rollouts come from different policies.
- Decode one greedy translation on the same 96 development questions per endpoint. Report verdict accuracy, English faithfulness and ordered Z3 equivalence overall and by dataset. Keep qualified English readings separate. Reuse prior reviews only for exact question and translation matches.
- For each switch, compare the two rewards on the same development questions. Count cases where the verdict stays correct while faithfulness is gained or lost. Also compare each branch to its own starting SFT checkpoint and to the full-budget SFT control. Use paired intervals resampling questions within dataset. Keep test questions out of the comparison.

The archived [one-epoch training draws](../../runs/clean192/s73/sweep/e1/learning_rates/paired_1e-4.csv) illustrate the difference in feedback. Of 1,536 fresh draws from the SFT checkpoint, 724 passed both checks, 356 gave the right verdict but failed ordered Z3 equivalence, and 456 failed both. A Z3 failure can reflect naming or alignment conventions. These counts alone cannot establish that an English translation is wrong.

The fixed learning rate came from a gold-FOL sweep after one epoch. This design compares the reward signals under a common training recipe. It cannot establish the best rate for verdict feedback or estimate variation across training seeds.
