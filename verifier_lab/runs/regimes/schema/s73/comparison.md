# Fixed-pass pilot with unequal training costs

Use these runs for calibration only. The SFT row is the shared starting checkpoint. The compute-matched SFT baseline continues training from it. See the [matched comparison](../../../flops/s73/comparison.md).

Development only, seed 73. Each budget is the number of distinct training problems per dataset. The same 96 development questions are used for all methods, 32 per dataset. Scores are percentages. A dash means the evaluation is pending.

| Total problems | Per dataset | Method | ProverQA | ProofWriter | ProntoQA | Mean accuracy | Formula match | Train seconds |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 48 | 16 | SFT | 56.2 | 75.0 | 68.8 | 66.7 | 38.5 | 18.6 |
| 48 | 16 | SFT + RL | 56.2 | 71.9 | 75.0 | 67.7 | 41.7 | 161.9 |
| 48 | 16 | SFT + OPD | 56.2 | 71.9 | 78.1 | 68.8 | 40.6 | 100.7 |
| 48 | 16 | RL | 15.6 | 0.0 | 0.0 | 5.2 | 1.0 | 267.4 |
| 48 | 16 | OPD | 9.4 | 0.0 | 0.0 | 3.1 | 1.0 | 156.3 |
| 192 | 64 | SFT | 75.0 | 100.0 | 100.0 | 91.7 | 75.0 | 72.6 |
| 192 | 64 | SFT + RL | 75.0 | 100.0 | 100.0 | 91.7 | 74.0 | 522.1 |
| 192 | 64 | SFT + OPD | 78.1 | 100.0 | 100.0 | 92.7 | 69.8 | 392.2 |
| 192 | 64 | RL | 15.6 | 0.0 | 0.0 | 5.2 | 0.0 | 1047.0 |
| 192 | 64 | OPD | 18.8 | 3.1 | 3.1 | 8.3 | 1.0 | 393.6 |

RL uses GRPO with solver verdict rewards. OPD gives the frozen teacher the verdict. Both second stages reuse the same questions as SFT. Training time includes the initial SFT cost for both continuations and excludes evaluation. Formula match checks ordered formula trees up to consistent renaming.

## RL training signal

An informative problem has at least one success and one failure among the four sampled translations. Only these problems contribute a nonzero group-relative advantage.

| Total problems | Method | Informative problems | Share |
|---:|---|---:|---:|
| 48 | SFT + RL | 24 | 50.0% |
| 48 | RL | 4 | 8.3% |
| 192 | SFT + RL | 20 | 10.4% |
| 192 | RL | 11 | 5.7% |
