# Allocating compute between SFT and GRPO at 1e-4

[Seven allocations](../../runs/clean192/s73/sweep/allocations_by_lr.csv) · [Plot](../../runs/clean192/s73/sweep/lr_1e-4/allocation.png) · [PDF](../../runs/clean192/s73/sweep/lr_1e-4/allocation.pdf) · [Compare translations](../../runs/clean192/s73/sweep/lr_1e-4/review.html)

**Six SFT epochs followed by GRPO gave the most correct verdicts (89/96). Three SFT epochs followed by GRPO gave the most faithful translations (74/96).** Three, five and six epochs tied on Z3 passes (70/96). Continued SFT scored 88, 72 and 67. The small observed gains over continued SFT remain uncertain on one seed and 96 development questions.

## Seven compute allocations

Each score cell gives **correct verdicts / faithful translations / Z3 passes** out of 96, using one greedy output per question. The percentages divide the 4.8 × 10¹⁵ target. The last column shows actual estimated model FLOPs for 1e-4 or the SFT control. Scores at the switch describe a lower-cost checkpoint. The SFT-only row gives the final control. All seven totals were within 0.86% of the target.

| SFT epochs | SFT / GRPO target (%) | SFT at switch | GRPO 5e-6 | GRPO 1e-4 | FLOPs (10¹⁵) |
|---|---:|---:|---:|---:|---:|
| 1 | 14.7 / 85.3 | 74 / 47 / 44 | 73 / 47 / 43 | 82 / 64 / 61 | 4.8230 |
| 2 | 29.4 / 70.6 | 88 / 70 / 64 | 88 / 70 / 64 | 84 / 69 / 68 | 4.8410 |
| 3 | 44.2 / 55.8 | 89 / 72 / 66 | 88 / 72 / 66 | 88 / 74 / 70 | 4.8299 |
| 4 | 58.9 / 41.1 | 88 / 71 / 67 | 88 / 73 / 68 | 86 / 69 / 66 | 4.8081 |
| 5 | 73.6 / 26.4 | 88 / 73 / 69 | 88 / 73 / 69 | 88 / 72 / 70 | 4.7851 |
| 6 | 88.3 / 11.7 | 88 / 72 / 66 | 88 / 73 / 68 | 89 / 73 / 70 | 4.8239 |
| SFT only | 100 / 0 | 88 / 72 / 67 | — | — | 4.8023 |

The [one-epoch learning rate comparison](LR_SWEEP.md) selected 1e-4 from four rates. We held it fixed across all six switch points. The effect depended on the SFT checkpoint. After one epoch, increasing the rate from 5e-6 to 1e-4 gained nine correct verdicts and 17 faithful translations. After two epochs it cost four correct verdicts and one faithful translation even as Z3 passes rose by four. This comparison leaves the optimal rate for later switches open.

![Development counts against realized SFT share](../../runs/clean192/s73/sweep/lr_1e-4/allocation.png)

## Which questions changed?

Compared with continued SFT, every gain at the six-epoch switch came from ProverQA. The extra correct verdict and the extra faithful translation came from **different questions**.

- **Medium 354** changed from True to the correct False verdict. The output matched the gold formula under Z3. The English review remained qualified because it used one predicate for general expertise and expertise in archaeology.
- **Easy 10** restored a consistent predicate for environmentalist. The solver already had the right verdict before the repair. The translation gained both faithfulness and a Z3 pass.
- **Medium 480** gained a Z3 pass. Both versions were faithful in the English review and both gave the correct verdict.

At the three-epoch switch, the final model gave correct verdicts on exactly the same questions as continued SFT. Three translations became faithful and one lost faithfulness. The net change was +2.08 percentage points, with a paired 95% interval from −2.08 to +6.25. At the six-epoch switch the verdict gain of +1.04 points had an interval from 0 to +3.13. These descriptive intervals use 20,000 paired bootstrap resamples of questions within each dataset. They do not capture training-seed variation or adjust for selecting a rate or switch on the same development set. [Paired comparisons](../../runs/clean192/s73/sweep/lr_1e-4/contrasts.csv)

## Dataset results

Each cell gives **correct verdicts / faithful translations / Z3 passes** out of 32 at the final checkpoint. [All scores before and after GRPO](../../runs/clean192/s73/sweep/lr_1e-4/checkpoints.csv)

| SFT epochs | ProverQA | ProofWriter | ProntoQA |
|---|---:|---:|---:|
| 1 | 20 / 9 / 7 | 31 / 26 / 25 | 31 / 29 / 29 |
| 2 | 20 / 8 / 7 | 32 / 29 / 29 | 32 / 32 / 32 |
| 3 | 24 / 13 / 9 | 32 / 29 / 29 | 32 / 32 / 32 |
| 4 | 22 / 11 / 8 | 32 / 26 / 26 | 32 / 32 / 32 |
| 5 | 24 / 12 / 10 | 32 / 28 / 28 | 32 / 32 / 32 |
| 6 | 25 / 13 / 10 | 32 / 28 / 28 | 32 / 32 / 32 |
| SFT only | 24 / 12 / 7 | 32 / 28 / 28 | 32 / 32 / 32 |

## What changed during GRPO?

Gains and losses below use the matching SFT checkpoint as the reference. A mixed group has at least one passing and one failing translation among four rollouts. Only these groups supply nonzero advantages. The number of visits depends on the remaining budget, response lengths and how many groups require updates. The realized SFT shares below also appear in the plot.

| SFT epochs | SFT share of realized FLOPs | GRPO visits | Mixed groups | GRPO updates | Verdicts gained / lost | Faithful gained / lost | Z3 gained / lost |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 14.65% | 216 | 73 | 20 | 10 / 2 | 19 / 2 | 19 / 2 |
| 2 | 29.19% | 282 | 37 | 24 | 0 / 4 | 3 / 4 | 5 / 1 |
| 3 | 43.88% | 228 | 27 | 20 | 0 / 1 | 3 / 1 | 5 / 1 |
| 4 | 58.77% | 180 | 19 | 16 | 1 / 3 | 4 / 6 | 5 / 6 |
| 5 | 73.82% | 117 | 11 | 10 | 1 / 1 | 2 / 3 | 4 / 3 |
| 6 | 87.87% | 51 | 6 | 6 | 1 / 0 | 2 / 1 | 5 / 1 |

## Protocol and checks

All runs used Qwen3-1.7B, seed 73, 64 cleaned training questions per dataset and binary logical equivalence against gold FOL. Each question appeared in SFT. GRPO reused the same pool, with no verdict labels or teacher. Each valid output had to match every ordered premise and query under the same Z3 and naming checks. The GRPO rate decayed from 1e-4 toward 2e-5 with compute. We evaluated the active final LoRA adapter. The [original 5e-6 allocation study](SWEEP.md) supplies the comparisons in the fourth column. We reused the one-epoch 1e-4 result and continued SFT and trained only the five missing continuations.

The first 96 training rollouts at every switch exactly matched the corresponding 5e-6 run. The audit replayed 4,296 training rewards and independently checked 4,178 parseable outputs. The remaining 118 failed validation. Across the 480 new development outputs there were 159 distinct question and text pairs. We reused 114 previous readings of identical outputs for the same question and reviewed 45 new pairs against the English. Qualified readings are excluded from the faithful count. This was a single AI review, without independent human validation. On ProverQA easy 297 after two epochs, the student conjoined the fact outside the quantified formula on the same line. Following the previous task-grammar ruling, this counted as an error. Accepting unrestricted FOL there would add one faithful translation to that row.

[Training design](../../runs/clean192/s73/sweep/lr_1e-4/design.json) · [Outputs and review notes](../../runs/clean192/s73/sweep/lr_1e-4/translations.csv) · [New English reviews](alloc_lr.tsv) · [Review rubric](DIRECT.md#how-i-read-each-output)

## Reproduction

From the repository root with the earlier sweep and one-epoch learning rate results present, the following commands check saved outputs and skip completed training. The queue should be empty with the archived review notes.

```bash
source env.sh
python -m supervision.alloc_lr run
for epoch in 1 2 3 4 5 6
do
    python -m paper.faithfulness.alloc_lr audit "$epoch"
done
python -m paper.faithfulness.alloc_lr queue
python -m paper.faithfulness.alloc_lr report
```
