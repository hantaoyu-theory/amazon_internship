# SFT and GRPO compute allocation

Updated 2026-12-28 21:21 UTC · 192 training questions · 96 development questions · Seed 73

The percentage in the status column measures progress through the GRPO budget. One visit generates four rollouts. Only groups with both rewards have nonzero advantages.

| SFT epochs | Target SFT share | Status | Batches | Updates | Prompt visits | Mixed groups | Passing rollouts |
|---:|---:|---|---:|---:|---:|---:|---:|
| 1 | 14.7% | Evaluation saved | 8 | 16 | 189 | 77 | 380 |
| 2 | 29.4% | Evaluation saved | 12 | 24 | 267 | 44 | 825 |
| 3 | 44.2% | Evaluation saved | 10 | 18 | 231 | 26 | 757 |
| 4 | 58.9% | Evaluation saved | 8 | 12 | 186 | 19 | 632 |
| 5 | 73.6% | Evaluation saved | 5 | 10 | 108 | 12 | 382 |
| 6 | 88.3% | Evaluation saved | 3 | 6 | 51 | 6 | 184 |

The continued-SFT baseline and the three-epoch branch reuse verified checkpoints. The two methods each gave 88 correct verdicts and 72 faithful translations out of 96.

[Full comparison](review.html) · [Results](summary.csv)
