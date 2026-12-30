# When does more supervised training help on ProverQA?

[Progress by step](../../runs/prover_curve/s73/curves.png) · [Progress by compute](../../runs/prover_curve/s73/curves_flops.png) · [Scores](../../runs/prover_curve/s73/summary.csv) · [Paired changes](../../runs/prover_curve/s73/pairs.csv) · [Compare translations](../../runs/prover_curve/s73/review.html)

**The highest measured verdict accuracy in each run came at 47% of the optimizer updates, about 26–27% of the training FLOPs.** The best strict faithfulness counts occurred at about 26%, 65% and 40% of the compute budget for 32, 64 and 128 training examples, respectively. These are descriptive maxima among eight checkpoints in one seed. The differences among nearby checkpoints are generally small.

![Verdict accuracy, strict faithfulness and gold FOL loss across three runs](../../runs/prover_curve/s73/curves.png)

## Eight checkpoints per run

Each cell gives **correct verdicts / strictly faithful translations**, each out of the same 150 development questions. The step column gives optimizer updates for the 32, 64 and 128 example pools in that order. Percentages are rounded. The [CSV](../../runs/prover_curve/s73/summary.csv) contains exact progress, loss and all category counts.

| Approx. steps | Updates for 32 · 64 · 128 | Training FLOPs used | 32 examples | 64 examples | 128 examples |
|---:|---:|---:|---:|---:|---:|
| 24% | 88 · 44 · 22 | 13% | 100 / 50 | 107 / 45 | 86 / 43 |
| 47% | 176 · 88 · 44 | 26–27% | 111 / 58 | 112 / 55 | 118 / 59 |
| 71% | 264 · 132 · 66 | 39–40% | 108 / 57 | 109 / 60 | 114 / 63 |
| 77% | 287 · 144 · 72 | 52–53% | 106 / 54 | 111 / 60 | 117 / 62 |
| 83–84% | 310 · 155 · 78 | 65–67% | 105 / 53 | 109 / 63 | 117 / 61 |
| 90% | 334 · 167 · 84 | 78–80% | 106 / 50 | 106 / 60 | 117 / 60 |
| 96–97% | 357 · 178 · 90 | 91–93% | 106 / 52 | 108 / 60 | 115 / 58 |
| 100% | 372 · 186 · 93 | 100% | 107 / 54 | 105 / 60 | 115 / 58 |

The initial SFT stage ended at 71% of updates. Continued SFT used larger batches, so this stage consumed about 60% of total training compute. Each of the three runs used about 3.2 × 10¹⁵ estimated training FLOPs in total. The [training design](FIXED_SFT.md) adjusts batch sizes and update frequency across data sizes. The comparisons therefore describe these allocations, with several factors changing together. There is no evaluation past 372, 186 or 93 updates.

![The same checkpoints plotted by fraction of actual estimated training FLOPs](../../runs/prover_curve/s73/curves_flops.png)

## What changed during continued SFT?

The table compares the end of initial SFT with the final model. Gains and losses count questions. Changes and 95% intervals are in percentage points. The paired bootstrap resamples 50 questions within each of the three difficulty groups for 20,000 replicates. These intervals describe question sampling only. They exclude seed and reviewer uncertainty and make no adjustment for multiple comparisons.

| Examples | Metric | Gains | Losses | Change | 95% interval |
|---:|---|---:|---:|---:|---:|
| 32 | Correct verdict | 8 | 9 | −0.7 | [−6.0, +4.7] |
| 32 | Faithful | 8 | 11 | −2.0 | [−7.3, +3.3] |
| 64 | Correct verdict | 10 | 14 | −2.7 | [−9.3, +4.0] |
| 64 | Faithful | 8 | 8 | 0.0 | [−5.3, +5.3] |
| 128 | Correct verdict | 3 | 2 | +0.7 | [−2.0, +3.3] |
| 128 | Faithful | 0 | 5 | −3.3 | [−6.7, −0.7] |

The 128-example run changed 48 translations from step 66 to step 93. It lost five faithful translations and gained none. **Four of the five losses still gave the correct verdict at both checkpoints.** On medium 366, the sentence “Victor lacks empathy” went from `lack_empathy(Victor)` to `¬lack_empathy(Victor)`. The solver answered Unknown at both checkpoints for the question about Noel. To inspect these four cases, open the [reader](../../runs/prover_curve/s73/review.html) and choose “Both correct, faithfulness changed” for the default pair.

From roughly 90% of steps to the end, the changes in correct / faithful counts were +1 / +4, −1 / 0 and −2 / −2. Late progress depended on the run and metric. With 32 examples there was a small recovery from a local low. The final model still fell short of step 176 on both metrics.

## How the scores were checked

The input data were the cleaned ProverQA development prompts, with 50 each from easy, medium and hard. Seed 73 and the evaluation prompts match the [fixed-budget comparison](FIXED_SFT.md). The GPU evaluated 21 saved intermediate adapters using the original greedy decoding settings. Each stage's current LoRA adapter remained active in FP32. For the continuation, the initial adapter was merged into the BF16 base as during training. The three original final generation files were verified by digest and rescored. The earlier endpoint counts reproduced exactly. The held-out test set was untouched and there was no new training.

Gold FOL loss is the total teacher-forced negative log likelihood divided by the 26,892 reference response tokens including EOS. Prompt tokens are excluded. The CSV also includes a mean giving equal weight to each question. At 64 examples the token-weighted loss increased from 0.0734 at step 44 to 0.1014 at step 155 while strict faithfulness rose from 45 to 63. Judging by loss alone would miss that gain.

The solver reads the generated text directly. An invalid or inconsistent theory gets no verdict credit. All valid verdicts were independently checked with Z3. The separate ordered Z3 reference comparison uses the established naming normalization. English faithfulness follows the [source review rubric](DIRECT.md). All premises and the query must be preserved. Qualified readings requiring an extra assumption are excluded from strict credit.

The 3,600 outputs contain 987 distinct question and translation pairs. Of these, 396 had earlier readings and 591 have [new AI judgments](prover_curve.tsv). I reviewed changed lines against English and the closest previously reviewed translation, or checked the full example. A single unambiguous error suffices to fail a translation. This is one unblinded AI review without independent human validation.

One earlier judgment was corrected in this analysis. The 32-example run produced the same translation at steps 88 and 264 on easy 369. The facts about Cesar and Heath were reversed in order but both were present. This counts as faithful, increasing the counts from 49 to 50 and from 56 to 57, respectively. The original study files are unchanged. The report checks consistent ratings for identical parsed premise multisets with the same query and source, preserving repeated claims.

## Reproduction

From the repository root with the saved training artifacts present, run the following commands. Existing evaluation files are reused by the first command. The second recomputes solver scores and joins the recorded English readings.

```bash
source env.sh
python -m supervision.prover_curve
python -m paper.faithfulness.prover_curve --final --refresh
python -m paper.faithfulness.prover_curve_report
python -m unittest paper.faithfulness.test_prover_curve
```

[Checkpoint and prompt hashes](../../runs/prover_curve/s73/plan.json) · [English, generations and judgments](../../runs/prover_curve/s73/translations.csv) · [Step plot PDF](../../runs/prover_curve/s73/curves.pdf) · [Compute plot PDF](../../runs/prover_curve/s73/curves_flops.pdf)
