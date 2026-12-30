# Separate SFT runs on the cleaned datasets

Each row starts from Qwen3-1.7B. Counts are out of 150 fixed development questions per dataset. The first 32 are the previous development sample. All numbers refer to the final continued-SFT checkpoint. Each run uses a budget of 25 trillion estimated model FLOPs per training question.

| Dataset | Train | Correct verdict | Faithful | Z3 passes | Epochs | Model FLOPs (10¹⁵) |
|---|---:|---:|---:|---:|---:|---:|
| ProverQA | 32 | 84 | 35 | 15 | 7.69 | 0.8010 |
| ProverQA | 64 | 103 | 52 | 24 | 7.70 | 1.6002 |
| ProverQA | 128 | 115 | 58 | 44 | 7.50 | 3.1994 |
| ProofWriter | 32 | 134 | 116 | 115 | 7.62 | 0.8010 |
| ProofWriter | 64 | 143 | 131 | 131 | 7.59 | 1.6004 |
| ProofWriter | 128 | 149 | 146 | 146 | 7.43 | 3.2007 |
| ProntoQA | 32 | 142 | 124 | 123 | 5.56 | 0.8005 |
| ProntoQA | 64 | 148 | 146 | 146 | 5.56 | 1.6010 |
| ProntoQA | 128 | 147 | 146 | 146 | 5.55 | 3.1982 |

[Scores and budgets](comparison.csv) · [English, predictions and notes](translations.csv) · [Design](design.json)

[Study notes](../../../paper/faithfulness/SOLO.md) · [Figure](scaling.png) · [PDF](scaling.pdf) · [Paired differences](pairs.csv) · [Translation reader](review.html)
