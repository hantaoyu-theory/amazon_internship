# Fixed data and estimated model FLOPs

Development only, seed 73. Each arm uses the same training questions within a budget. The three FOL arms all start with the same three SFT passes, charged in full. SFT continues supervised training. RL and OPD alone start from the base model.

Model costs are in quadrillions of FLOPs (10¹⁵), including the shared prefix. The primary results accept totals within ±5%. GPU hours are elapsed training time on one device. Passes exclude the three initial SFT passes and count each group of four rollouts as one prompt visit. See summary.json for the breakdown and any excluded scores.

| Problems | Method | Target | Actual | Initial SFT | GPU hours | Further passes | Updates total | Dev accuracy % | Formula match % | Status |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 192 | SFT | 4.80 | 4.802 | 2.130 | 0.045 | 3.77 | 127 | 92.7 | 74.0 | Matched |
| 192 | SFT + RL | 4.80 | 4.794 | 2.130 | 0.132 | 1.20 | 116 | 90.6 | 74.0 | Matched |
| 192 | SFT + OPD | 4.80 | 4.811 | 2.130 | 0.083 | 1.38 | 107 | 91.7 | 72.9 | Matched |
| 192 | RL | 4.80 | 4.808 | 0.000 | 0.475 | 2.50 | 36 | 5.2 | 0.0 | Matched |
| 192 | OPD | 4.80 | 4.811 | 0.000 | 0.183 | 2.36 | 20 | 5.2 | 1.0 | Matched |
| 768 | SFT | 19.20 | 19.206 | 8.754 | 0.177 | 3.59 | 499 | 94.8 | 78.1 | Matched |
| 768 | SFT + RL | 19.20 | 19.185 | 8.754 | 0.585 | 1.34 | 452 | 92.7 | 80.2 | Matched |
| 768 | SFT + OPD | 19.20 | 19.205 | 8.754 | 0.345 | 1.30 | 426 | 91.7 | 75.0 | Matched |
| 768 | RL | 19.20 | 19.247 | 0.000 | 1.593 | 2.03 | 124 | 9.4 | 0.0 | Matched |
| 768 | OPD | 19.20 | 19.203 | 0.000 | 0.699 | 2.27 | 73 | 13.5 | 1.0 | Matched |

Each score averages 32 held-out problems per dataset. The shared checkpoint itself is excluded from the comparisons. See summary.json for per-dataset results, rollout tokens, teacher tokens and mixed-reward groups.

## Estimated cost by component

All entries use 10¹⁵ FLOPs. Student updates include supervised continuation, GRPO updates or the student side of OPD. The old policy is evaluated only on groups with mixed rewards.

| Problems | Method | Initial SFT | Rollouts | Old policy | Teacher | Student updates |
|---:|---|---:|---:|---:|---:|---:|
| 192 | SFT | 2.130 | 0.000 | 0.000 | 0.000 | 2.672 |
| 192 | SFT + RL | 2.130 | 1.709 | 0.190 | 0.000 | 0.765 |
| 192 | SFT + OPD | 2.130 | 0.486 | 0.000 | 1.219 | 0.977 |
| 192 | RL | 0.000 | 3.959 | 0.169 | 0.000 | 0.680 |
| 192 | OPD | 0.000 | 0.873 | 0.000 | 2.182 | 1.756 |
| 768 | SFT | 8.754 | 0.000 | 0.000 | 0.000 | 10.452 |
| 768 | SFT + RL | 8.754 | 7.791 | 0.526 | 0.000 | 2.114 |
| 768 | SFT + OPD | 8.754 | 1.895 | 0.000 | 4.746 | 3.810 |
| 768 | RL | 0.000 | 12.841 | 1.275 | 0.000 | 5.131 |
| 768 | OPD | 0.000 | 3.487 | 0.000 | 8.702 | 7.014 |

## Paired differences

Wins and losses count held-out questions solved by exactly one method. Differences are percentage points in mean solver accuracy.

| Problems | Method | Reference | Wins | Losses | Difference |
|---:|---|---|---:|---:|---:|
| 192 | SFT + RL | Continued SFT | 0 | 2 | -2.08 |
| 192 | SFT + OPD | Continued SFT | 1 | 2 | -1.04 |
| 192 | OPD | RL | 3 | 3 | +0.00 |
| 768 | SFT + RL | Continued SFT | 0 | 2 | -2.08 |
| 768 | SFT + OPD | Continued SFT | 1 | 4 | -3.12 |
| 768 | OPD | RL | 12 | 8 | +4.17 |
