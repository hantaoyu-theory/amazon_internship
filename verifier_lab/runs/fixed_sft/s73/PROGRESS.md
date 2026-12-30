# Continued SFT at fixed total compute

Each row starts from Qwen3-1.7B. Counts are out of 150 fixed development questions per dataset. The first 32 are the previous development sample. All numbers refer to the final continued-SFT checkpoint. Each model has a total budget of 3.2 × 10¹⁵ estimated FLOPs. The 128-example rows are reused.

| Dataset | Train | Correct verdict | Faithful | Z3 passes | Updates | Epochs | Model FLOPs (10¹⁵) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ProverQA | 32 | 107 | 54 | 37 | 372 | 30.62 | 3.1980 |
| ProverQA | 64 | 105 | 60 | 44 | 186 | 15.36 | 3.2022 |
| ProverQA | 128 | 115 | 58 | 44 | 93 | 7.50 | 3.1994 |
| ProofWriter | 32 | 149 | 145 | 145 | 372 | 30.50 | 3.1995 |
| ProofWriter | 64 | 148 | 147 | 146 | 186 | 15.22 | 3.2004 |
| ProofWriter | 128 | 149 | 146 | 146 | 93 | 7.43 | 3.2007 |
| ProntoQA | 32 | 145 | 141 | 141 | 324 | 22.25 | 3.2022 |
| ProntoQA | 64 | 150 | 149 | 149 | 162 | 11.11 | 3.1979 |
| ProntoQA | 128 | 147 | 146 | 146 | 81 | 5.55 | 3.1982 |

[Scores and budgets](comparison.csv) · [English, predictions and notes](translations.csv) · [Design](design.json)

[Study notes](../../../paper/faithfulness/FIXED_SFT.md) · [Figure](scaling.png) · [PDF](scaling.pdf) · [Paired differences](pairs.csv) · [Translation reader](review.html)
