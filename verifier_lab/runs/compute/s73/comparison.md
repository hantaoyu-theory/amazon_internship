# Fixed data and training time

Development only, seed 73. Each arm uses the same training questions within a budget. The three FOL arms all start with the same three SFT passes, charged in full. SFT continues supervised training. RL and OPD alone start from the base model.

Times are seconds on one GPU including loading, rollouts, verification, optimization and teacher calls. Excludes evaluation and checkpoint writes. The acceptance window is ±5% of target. Scores for runs outside that window stay in summary.json and are excluded here. Passes count visits to all training prompts once, before expanding RL groups of four.

| Problems | Method | Target | Actual | Initial SFT | Further passes | Updates total | Dev accuracy % | Formula match % | Status |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 192 | SFT | 480 | 481.2 | 72.6 | 17.25 | 234 | 90.6 | 71.9 | Matched |
| 192 | SFT + RL | 480 | 490.8 | 72.6 | 1.25 | 112 | 91.7 | 74.0 | Matched |
| 192 | SFT + OPD | 480 | 487.5 | 72.6 | 2.50 | 116 | 92.7 | 75.0 | Matched |
| 192 | RL | 480 | 677.4 | 0.0 | 1.00 | 12 | — | — | Outside budget |
| 192 | OPD | 480 | 496.1 | 0.0 | 1.62 | 13 | 5.2 | 1.0 | Matched |

Each score averages 32 held-out problems per dataset. The shared checkpoint itself is excluded from the comparisons. See summary.json for per-dataset results, rollout tokens, teacher tokens and mixed-reward groups.

## Paired differences

Wins and losses count held-out questions solved by exactly one method. Differences are percentage points in mean solver accuracy.

| Problems | Method | Reference | Wins | Losses | Difference |
|---:|---|---|---:|---:|---:|
| 192 | SFT + RL | Continued SFT | 4 | 3 | +1.04 |
| 192 | SFT + OPD | Continued SFT | 6 | 4 | +2.08 |
