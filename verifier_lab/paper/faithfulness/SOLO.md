# Separate continued SFT on each dataset

For the same data sizes with the **same total FLOPs per run**, see the [fixed-compute comparison](FIXED_SFT.md).

[Figure](../../runs/solo_sft/s73/scaling.png) · [PDF](../../runs/solo_sft/s73/scaling.pdf) · [Results](../../runs/solo_sft/s73/comparison.csv) · [Paired changes](../../runs/solo_sft/s73/pairs.csv) · [Inspect the translations](../../runs/solo_sft/s73/review.html) · [All judgments](../../runs/solo_sft/s73/translations.csv)

**ProntoQA was near ceiling at 64 examples. ProofWriter still gained 10 percentage points of faithfulness with 128. ProverQA had the most headroom.** Doubling the ProverQA training set from 64 to 128 increased verdict accuracy by eight points and strict faithfulness by four. The paired interval for the latter includes zero.

These are single-seed development results. **Total compute doubled with each doubling of data.** The estimates describe this particular SFT recipe. They do not isolate the effect of label count at fixed total compute.

![Verdict accuracy and faithful translations by training size](../../runs/solo_sft/s73/scaling.png)

## Development counts

Each row uses 150 questions. **Hidden errors** are the subset of clear translation errors that still produce a correct verdict. **Valid** counts any True, False or Unknown verdict. Epochs and steps include both stages. FLOPs are in units of 10¹⁵.

| Dataset | Train | Correct | Faithful | Qualified | Errors | Hidden errors | Valid | Z3 | Steps | Epochs | FLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ProverQA | 32 | 84 | 35 | 11 | 104 | 39 | 115 | 15 | 27 | 7.69 | 0.8010 |
| ProverQA | 64 | 103 | 52 | 15 | 83 | 38 | 130 | 24 | 47 | 7.70 | 1.6002 |
| ProverQA | 128 | 115 | 58 | 29 | 63 | 32 | 141 | 44 | 93 | 7.50 | 3.1994 |
| ProofWriter | 32 | 134 | 116 | 0 | 34 | 18 | 136 | 115 | 27 | 7.62 | 0.8010 |
| ProofWriter | 64 | 143 | 131 | 0 | 19 | 12 | 145 | 131 | 47 | 7.59 | 1.6004 |
| ProofWriter | 128 | 149 | 146 | 0 | 4 | 3 | 150 | 146 | 93 | 7.43 | 3.2007 |
| ProntoQA | 32 | 142 | 124 | 0 | 26 | 18 | 149 | 123 | 23 | 5.56 | 0.8005 |
| ProntoQA | 64 | 148 | 146 | 0 | 4 | 2 | 149 | 146 | 41 | 5.56 | 1.6010 |
| ProntoQA | 128 | 147 | 146 | 0 | 4 | 1 | 150 | 146 | 81 | 5.55 | 3.1982 |

The greatest relative deviation from target compute was 0.121%. One ProntoQA output at 32 reached the generation cap and lacked a complete query. It counts as incorrect and unfaithful.

## What did the extra 64 labels buy?

The same questions are paired between the 64- and 128-label models. Gains and losses count questions. Differences and intervals are in percentage points. The [complete comparison](../../runs/solo_sft/s73/pairs.csv) includes the other two pairs of sizes, Z3 and valid outputs.

| Dataset | Metric | Gains | Losses | Change | 95% interval |
|---|---|---:|---:|---:|---:|
| ProverQA | Verdict | 18 | 6 | +8.0 | [+2.0, +14.0] |
| ProverQA | Faithful | 11 | 5 | +4.0 | [-1.3, +9.3] |
| ProofWriter | Verdict | 7 | 1 | +4.0 | [+0.7, +8.0] |
| ProofWriter | Faithful | 19 | 4 | +10.0 | [+4.0, +16.0] |
| ProntoQA | Verdict | 2 | 3 | -0.7 | [-3.3, +2.0] |
| ProntoQA | Faithful | 4 | 4 | +0.0 | [-4.0, +4.0] |

These are percentile intervals from 20,000 paired question bootstrap replicates, stratified by difficulty on ProverQA. They reflect which development questions were sampled. They omit uncertainty from training seeds, the choice of training subset and the English judgments. Small changes near the ceiling are especially hard to resolve.

With ProofWriter, 12 of the 19 new faithful translations already gave the right verdict at 64. For ProverQA, that figure is 10 of 11. Verdict accuracy alone misses most of these translation improvements.

## ProverQA by difficulty

Each cell is correct verdicts / faithful translations, each out of 50. The random training draws contain 10/9/13, 22/19/23 and 41/39/48 easy/medium/hard questions respectively.

| Difficulty | 32 | 64 | 128 |
|---|---:|---:|---:|
| Easy | 37 / 23 | 42 / 33 | 42 / 34 |
| Medium | 30 / 11 | 36 / 14 | 42 / 18 |
| Hard | 17 / 1 | 25 / 5 | 31 / 6 |

From 64 to 128 the verdict improved on 18 questions and regressed on six. Of the 83 translations with clear errors at 64, 11 became faithful and 16 became qualified. Five faithful and two qualified translations acquired a clear error. This reduces the error count by 20, with a net gain of six strictly faithful translations. On hard questions 31/50 verdicts were right at 128, while only 6/50 full translations were faithful. Each single wrong premise can cost a full translation point, so longer problems also offer more chances to fail.

Most of the net verdict gain came from the model producing a usable output more often. At 64 there were 14 invalid and six inconsistent outputs. At 128 those counts fell to seven and two. On questions where only one model produced a verdict, the larger model gained 11 correct answers and lost one. On the 128 questions where both produced a verdict, it gained seven and lost five. The latter is a descriptive subset selected by both outputs.

### Reference checks

Two ProverQA questions were judged faithful yet received a different verdict from the reference at both 64 and 128. I replaced one line at a time in a temporary copy of each reference and reran the solver. Each of these changes alone shifted the answer from False to Unknown.

- **Hard 487, premise 6** allows intelligence and practical experience to coexist. The reference uses exclusive or. The predictions use inclusive or.
- **Hard 150, premise 13** requires both calmness and clear communication to infer leadership. The reference makes calmness alone imply communication and leadership. The predictions use both antecedents.

The published labels and the stored dataset are unchanged. The reader's “Faithful with a different verdict” filter shows these examples and the reference text. Conversely, two 128-example translations passed Z3 despite an apparent English error. In medium 8 premise 3 and hard 49 premise 1, both the prediction and reference impose exclusivity where the English leaves room for overlap. These targeted checks cannot estimate the prevalence of annotation errors.

## Comparison with the earlier pooled run

These numbers use **only the original 32 development questions per dataset**. Each cell gives the number correct / faithful. The pooled model used 64 labels per dataset and one shared compute budget. Each standalone model at 64 used the same in-domain training questions with approximately one third of the pooled budget.

| Dataset | Separate 32 | Separate 64 | Separate 128 | Pooled 192 |
|---|---:|---:|---:|---:|
| ProverQA | 14 / 6 | 21 / 9 | 21 / 10 | 24 / 12 |
| ProofWriter | 31 / 26 | 31 / 29 | 32 / 31 | 32 / 28 |
| ProntoQA | 29 / 25 | 31 / 30 | 30 / 30 | 32 / 32 |

This small subset misses the 12 additional correct ProverQA verdicts seen on the larger development set. Differences between the standalone and [pooled results](../../runs/clean192/s73/sweep/translations.csv) combine changes in training mix and per-model compute.

## What changed between runs

Each of the nine runs starts independently from Qwen3-1.7B. A model sees only its own dataset. Within each dataset, the first 32 training questions are included in the 64, which are included in the 128. Seed 73 selects one question from each of a set of distinct contexts. The 64 are exactly the questions contributed by that dataset to the earlier cleaned 192-question experiment. We checked the IDs, worlds and context text for train–development overlap and excluded reserved test IDs.

The only targets are the cleaned gold FOL premises, query and end token. Loss is masked on the prompt. We use the same schema prompt for fitting and evaluation. No teacher, verdict labels, generated examples or rewards enter the updates.

- Three initial supervised epochs use rank-16 LoRA, AdamW, a maximum batch size of 6 and a starting learning rate of 1.6 × 10⁻⁴.
- We merge the initial adapter, start a fresh rank-16 adapter and continue supervised training on the same examples with a maximum batch size of 24 and an initial rate of 6 × 10⁻⁵. Both rates decay linearly toward 20% of their starting values. Partial batches at epoch ends are allowed.
- The [budget](../../supervision/flops.py) is 25 trillion estimated model FLOPs per unique training question, including the first three epochs. We round the last batch to the closest example boundary. Total targets are 0.8, 1.6 and 3.2 × 10¹⁵ FLOPs. This estimates performance when data **and total compute scale together**. Sequence lengths affect how many epochs fit.
- We saved epoch checkpoints and used only the final model. The evaluation keeps the final adapter active. Each model greedily generates one translation per question with a 768-token limit. The 150 development questions are identical across sizes within each dataset and include the 32 previously evaluated. All reserved test questions remain untouched.

## How to read the scores

**Correct** counts the solver verdict on the raw generation matching the dataset verdict. A generation that fails to produce a valid verdict counts as wrong. We reran the solver against the source labels and cross-checked valid predictions with an independent parser and Z3.

**Faithful** requires every premise and the query to preserve the source English. A changed premise counts as an error even when the final verdict stays correct. We accept consistent aliases and equivalent rewrites. A **qualified** case requires an extra assumption, for example an implicit restriction to horses or an inclusive interpretation of a bare “either … or”. We count these separately and exclude them from the faithful numerator. See the [reading conventions](DIRECT.md).

**Z3** is a stricter automated comparison to the cleaned reference in its vocabulary. Each premise in order and the query must be equivalent. The check can reject a semantically sound translation that uses different predicate names or corrects an error in the reference. It also cannot establish that the reference faithfully represents the English.

**Review coverage.** There are 1,350 predictions and 791 distinct question–output pairs. I used 439 new AI readings covering 499 outputs and reused prior AI judgments for 213 outputs with identical question, source text and generation. For a changed translation I compared the changed lines against English and the prior reading, or reviewed the full pair. One definite wrong claim suffices for an error. All 450 ProverQA outputs have an AI reading, including 41 reused from earlier experiments.

For the 638 remaining ProofWriter and ProntoQA outputs, a [controlled English parser](solo_templates.py) compiled each source sentence to logic. The student had to agree on every premise and the query after the naming rules. The compiler matches the references for all 6,835 source sentences and queries on these two development sets. I reviewed disagreements separately. The English readings have no independent human validation and the reviewer knew the training sizes.

## Reproduction

The [design](../../runs/solo_sft/s73/design.json) freezes IDs, cleaned-bank hashes, per-question costs and budgets. Each run directory contains both adapters, update logs, question order, an audit, the raw predictions in `final.jsonl` and a checked score cache. The [review file](solo.tsv) keys new readings by question ID and exact output digest. The scripts also use the existing clean-192 study for its shared subset and previous judgments.

From the project root, with the model, cleaned datasets and prior review artifacts in place, run

```bash
source env.sh
python -m supervision.solo_sft run
python -m paper.faithfulness.solo --refresh --final
python -m paper.faithfulness.solo_report
```

Completed training and generation jobs are reused. If generations change, run the scorer without `--final` first and review any new entries in `pending.json` against the English. The final report requires full review coverage.
