# ProverQA verdict-only GRPO

Each count uses 150 development questions. Faithfulness requires all premises and the query. A blank score means review is still in progress.

| SFT gold | Fresh verdicts | Batches | Mixed groups | Correct | Faithful |
|---:|---:|---:|---:|---:|---:|
| 128 | 0 | 0 | 0 | 118 | 59 |
| 32 | 0 | 0 | 0 | 111 | 58 |
| 64 | 0 | 0 | 0 | 112 | 55 |
| 32 | 16 | 1 | 3 | 102 | 53 |
| 64 | 16 | 1 | 7 | 108 | 60 |
| 32 | 64 | 3 | 13 | 101 | 47 |
| 64 | 64 | 3 | 17 | 101 | 54 |
| 32 | 256 | 11 | 63 | 99 | 44 |
| 64 | 256 | 11 | 69 | 106 | 48 |
| 32 | 1024 | 43 | 184 | 118 | 63 |
| 64 | 1024 | 43 | 222 | 117 | 61 |

The horizontal lines in the figure mark the 128-gold SFT model. The x-axis shows the sampled budgets in order.

![Comparison](curves.png)
