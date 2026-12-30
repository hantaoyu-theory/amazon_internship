# How to read the learning curves

We compare continued SFT, SFT followed by GRPO, and SFT followed by on-policy distillation. Each method starts from the same saved Qwen3–1.7B LoRA adapter after three epochs of gold FOL supervision. The training sets have either 64 or 256 questions per dataset. Each method reuses its training questions. The data, question ordering for the first pass, starting weights and target model FLOPs are matched within a size. The continuations can revisit different numbers of questions within that budget.

## Progress

- 0% is the saved three-epoch SFT checkpoint. 100% is the actual final checkpoint of that continuation. The initial three epochs have a separate view.
- The primary x-axis is 100 times completed minibatches divided by all minibatches in the continuation. The other options use optimizer updates and estimated model FLOPs in the same formula. The denominator is specific to the method, size and repeat.
- One continuation batch includes up to 24 questions with equal representation across datasets. SFT and OPD take one optimizer step per batch. GRPO samples four answers per question. A batch with mixed rewards within at least one group produces two optimizer steps. A fully uniform batch produces none. The same update count can therefore appear at multiple batch steps.
- Estimated total model FLOPs, including the initial SFT stage, target 4.8 and 19.2 quadrillion. The FLOP axis uses the realized cost of the continuation alone. Computation for evaluation stays outside the training budget. See [the estimator](../../supervision/flops.py).
- Periodic development evaluations use the nearest available checkpoint to each requested fraction. The 192-question GRPO repeat has eight distinct saved continuation checkpoints because the original saving schedule used FLOP milestones that sometimes fell in the same batch. Its greedy checkpoints occur at 20%, 40%, 50%, 80% and 100%. All markers represent measurements at their actual percentages. The lines between them guide the eye. The raw CSVs include every numerator and denominator.

## Measurements

Development uses the same 96 held-out questions throughout, 32 per dataset. The test split is untouched. Every student input contains the English task without its gold label or verdict.

- At roughly 10% intervals we score each gold FOL response and its end token with teacher forcing at temperature 1. We average the negative log-likelihood over tokens in each response, then over questions. Lower loss indicates higher likelihood of that particular reference string. The CSV also records a token-pooled estimate. Both exclude the prompt and padding.
- At roughly 20% intervals we greedily generate one translation per question and run the solver. Invalid and inconsistent outputs receive zero. Structural match compares the ordered formula trees up to a consistent renaming of symbols. Both metrics can miss semantic errors. The [direct faithfulness review](../faithfulness/PAIRED.md) covers the original endpoints only.
- Training loss uses the objective of each method. SFT minimizes gold response cross-entropy. OPD minimizes the forward KL divergence from the frozen Qwen3–4B teacher conditioned on the verdict, evaluated at the student's sampled prefixes at temperature 0.8. GRPO uses binary solver rewards and a clipped policy loss. We plot the signed loss on the second pass, summed over contributing draws in a dataset and divided by all draws from that dataset in the batch. The first pass has nearly zero mean by construction. Dataset batches without a mixed group have no measured policy loss. The signal view reports the share of mixed groups and the fraction of correct draws, including uniform groups.
- Raw training losses have different units and targets across methods. The development FOL loss supplies the common scale. Repeated training questions help control for minibatch composition, although the sampled OPD prefixes can change.
- The paired development file compares the last checkpoint with the shared starting point and with the preceding greedy checkpoint. Negative changes in NLL indicate improvement. The 95% percentile intervals resample the same 32 questions in pairs 10,000 times. They describe question sensitivity for one seed. They exclude training-seed variability and have no multiple-comparison correction.

## Provenance

The historical runs saved aggregate minibatch losses and final weights. Per-dataset losses and intermediate models come from fresh instrumented repeats at seed 73. Exact weight comparisons found differences even with the same recipe. Each continuation loads the historical shared adapter directly. A separate repeat traces the initial three SFT epochs. The original endpoint weights supply a separate set of fixed development losses and the original greedy predictions are reused after rechecking each verdict.

Only the 768-question RL and OPD repeats use a CUDA graph with variable-length FlashAttention for incremental sampling during training. Prefill, teacher scoring, gradient computation and every development evaluation use the original SDPA backend. Rounding differences can change sampled trajectories. Historical results stay separate from the plotted repeats.

## Reproduction

With the local models, labeled data and original runs available, run these commands in the project root.

```bash
source env.sh
bash supervision/curve_run.sh
```

The training stages can run sequentially on a single GPU. Completed stages and cached development results are reused. A partial training directory raises an error to prevent an accidental overwrite. Run `python -m supervision.curve_report` to rebuild the viewer from completed evaluations. Run `python -m supervision.curve_summary` after all checkpoints finish to validate coverage, shared training IDs and budget alignment and write the paired comparisons.

Use `MPLBACKEND=Agg python -m supervision.curve_figure` to regenerate the eight-panel overview and a four-panel plot for each training size. The average is the arithmetic mean of the three dataset losses at the same checkpoint. Each dataset has 32 questions, so this equals the mean over 96 questions. The viewer and its CSVs are in `runs/curves/s73/report`. It works offline. Printing the viewer exports all eight pages with the selected progress axis. The `start` rows of the development CSV record the actual common starting point for each method. The `repeat` rows give instrumented measurements. The `original` rows give the historical endpoints and, in the training CSV, recovered rollout statistics.
