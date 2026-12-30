# Learning rate comparison

Updated 2026-12-28 23:55 UTC · One epoch of SFT · 192 training questions · 96 development questions · Seed 73

| GRPO rate | Progress | GRPO batches | Updates | Visits | Mixed groups |
|---|---|---:|---:|---:|---:|
| 5e-6 | Baseline verified | 8 | 16 | 189 | 77 |
| 2e-5 | Evaluated | 9 | 18 | 198 | 77 |
| 5e-5 | Evaluated | 8 | 16 | 186 | 79 |
| 1e-4 | Evaluated | 11 | 20 | 216 | 73 |

## Reviewed development results

Counts out of 96. Each score uses a single greedy translation.

| Policy | Correct verdict | Faithful | Z3 pass |
|---|---:|---:|---:|
| One SFT epoch | 74 | 47 | 44 |
| 5e-6 | 73 | 47 | 43 |
| 2e-5 | 75 | 50 | 47 |
| 5e-5 | 81 | 60 | 56 |
| 1e-4 | 82 | 64 | 61 |
| Two SFT epochs | 88 | 70 | 64 |
| Continued SFT | 88 | 72 | 67 |

## Frozen evaluations

Z3 pass rates from eight draws per question.

| Policy | Training | Development |
|---|---:|---:|
| One SFT epoch | 47.14% | 35.55% |
| 5e-6 | 48.05% | 36.20% |
| 2e-5 | 52.86% | 38.15% |
| 5e-5 | 61.46% | 48.70% |
| 1e-4 | 66.60% | 55.47% |

[Greedy scores](summary.csv) · [Translations and review notes](translations.csv)

[Plot](learning_rates.png) · [Compare translations](review.html) · [Paired sampling results](sampled.csv) · [Full report](../../../../../../paper/faithfulness/LR_SWEEP.md)
