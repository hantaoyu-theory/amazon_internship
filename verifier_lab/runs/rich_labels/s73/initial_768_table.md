# How much gold FOL? Development sweep

Seed 73. All arms use the same 768 training questions and target 19.2 × 10¹⁵ model FLOPs. The 0 and 768 rows are original endpoints. The three intermediate levels use new continuations. Counts cover the same 96 development questions. Valid means a consistent theory that returns a verdict. Faithfulness requires separate review.

| Gold | Method | FLOPs (10¹⁵) | Valid | Correct | ProverQA | ProofWriter | ProntoQA | Status |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 0 | RL | 19.247 | 24 | 9 | 4 | 2 | 3 | Matched |
| 0 | OPD | 19.203 | 28 | 13 | 7 | 4 | 2 | Matched |
| 24 | SFT + RL | — | — | — | — | — | — | Pending |
| 24 | SFT + OPD | — | — | — | — | — | — | Pending |
| 96 | SFT + RL | — | — | — | — | — | — | Pending |
| 96 | SFT + OPD | — | — | — | — | — | — | Pending |
| 192 | SFT + RL | — | — | — | — | — | — | Pending |
| 192 | SFT + OPD | — | — | — | — | — | — | Pending |
| 768 | SFT + RL | 19.185 | 94 | 89 | 25 | 32 | 32 | Matched |
| 768 | SFT + OPD | 19.205 | 91 | 88 | 24 | 32 | 32 | Matched |
| 768 | SFT | 19.206 | 95 | 91 | 27 | 32 | 32 | Matched |
