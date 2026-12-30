# Verdict reward and gold-FOL reward after SFT

Updated 2026-12-29 17:46 UTC · Qwen3-1.7B · 192 training questions · 96 development questions · GRPO 1e-4

Each cell gives correct verdicts / faithful translations / Z3 passes out of 96. The percentages show the target allocation.

| SFT epochs | SFT / GRPO (%) | SFT | Gold-FOL reward | Verdict reward |
|---|---:|---:|---:|---:|
| 1 | 14.7 / 85.3 | 74 / 47 / 44 | 82 / 64 / 61 | 77 / 54 / 51 |
| 2 | 29.4 / 70.6 | 88 / 70 / 64 | 84 / 69 / 68 | 84 / 68 / 66 |
| 3 | 44.2 / 55.8 | 89 / 72 / 66 | 88 / 74 / 70 | 89 / 70 / 65 |
| 4 | 58.9 / 41.1 | 88 / 71 / 67 | 86 / 69 / 66 | 88 / 69 / 65 |
| 5 | 73.6 / 26.4 | 88 / 73 / 69 | 88 / 72 / 70 | 87 / 70 / 65 |
| 6 | 88.3 / 11.7 | 88 / 72 / 66 | 89 / 73 / 70 | 88 / 74 / 68 |
| SFT only | 100 / 0 | 88 / 72 / 67 | — | — |

## Training

| SFT epochs | Status | GRPO visits | Mixed groups | Updates |
|---:|---|---:|---:|---:|
| 1 | Reviewed | 207 | 65 | 18 |
| 2 | Reviewed | 303 | 28 | 20 |
| 3 | Reviewed | 252 | 22 | 20 |
| 4 | Reviewed | 195 | 13 | 12 |
| 5 | Reviewed | 126 | 8 | 10 |
| 6 | Reviewed | 60 | 5 | 6 |

[Table](comparison.csv) · [Compare translations](review.html) · [Shared first batches](first_batch.csv) · [Paired intervals](contrasts.csv) · [Plot](rewards.png)
