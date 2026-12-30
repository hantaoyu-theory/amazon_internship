# ProverQA at fixed SFT and GRPO compute

C is 3.316 and R is 36 in units of 10¹⁵ estimated model FLOPs. SFT alone uses C. Every positive verdict budget uses C + R. Passes equal total visits divided by unique questions. Scores are counts out of 150.

Each policy translates the same 150 English development questions. Correct compares the raw solver verdict with the source. Faithful requires every English assertion and the query to survive. The Both column counts questions meeting both conditions. A dash means scoring is pending.

[How faithfulness is scored](../../paper/curves/faithfulness_512.md) · [128-gold accuracy comparison](accuracy_128.png) · [128-gold faithfulness comparison](faithfulness_128.png) · [256-gold accuracy comparison](accuracy_256.png) · [256-gold faithfulness comparison](faithfulness_256.png) · [512-gold accuracy comparison](accuracy_512.png) · [512-gold faithfulness comparison](faithfulness_512.png) · [Two-stage scores](stages_points.csv) · [Two-stage judgments](stages_translations.csv) · [Seed 293 accuracy](accuracy_seed293.png) · [Seed 293 faithfulness](faithfulness_seed293.png) · [Seed 293 checkpoint scores](quarters_points.csv) · [Seed 293 judgments](quarters_translations.csv) · [Catch-up curves](catchup.png) · [Differences from pure SFT](catchup_gaps.png) · [Catch-up across seeds](catchup_repeats.png) · [All baseline comparisons](catchup.csv) · [Endpoint plot](curves.png) · [PDF](curves.pdf) · [21 main runs](initial_summary.csv) · [Compare translations](review.html) · [Intermediate scores](ACCURACY.md) · [GRPO accuracy](accuracy_curves.png) · [SFT accuracy](accuracy_sft.png) · [Accuracy across seeds](accuracy_repeats.png) · [All accuracy points](accuracy_points.csv) · [Halfway faithfulness checks](half.csv) · [GRPO by compute decile](training_windows.csv) · [Copied queries](query_copy.csv) · [Changes from SFT](transitions.csv) · [Universal rules](universal_scope.csv) · [Explicit overlap](or_both.csv) · [Original grid crossings](grid_crossings.csv) · [Three-seed comparisons](confirmations.csv) · [All generations](translations.csv) · [Training audit](training.csv) · [Crossings](crossings.csv) · [Paired differences](paired.csv) · [Protocol](../../supervision/SUBSTITUTION_FIXED.md)

| Experiment | Planned | Evaluated | Reviewed |
|---|---:|---:|---:|
| Main grid | 21 | 21 | 21 |
| Repeats on two other seeds | 18 | 18 | 16 |
| Exploratory midpoints | 6 | 0 | 0 |

The main grid has five SFT baselines and 16 GRPO continuations. Each additional seed repeats four baselines and five selected continuations. The midpoint rule chooses extra verdict counts only after the original scores are available. Halfway checkpoint evaluations are separate from these run counts.

## Main experiment on seed 73

| Gold FOL | New verdicts | GRPO visits | Correct | Faithful | Both | Qualified | Error | Pending |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0 | 0 | 101 | 56 | 56 | 20 | 74 | 0 |
| 32 | 256 | 3845 | 117 | 60 | 58 | 35 | 55 | 0 |
| 32 | 512 | 2978 | 111 | 52 | 50 | 29 | 69 | 0 |
| 32 | 1024 | 2831 | 114 | 62 | 60 | 31 | 57 | 0 |
| 32 | 2048 | 3088 | 121 | 43 | 43 | 7 | 100 | 0 |
| 64 | 0 | 0 | 103 | 61 | 59 | 26 | 63 | 0 |
| 64 | 256 | 4888 | 50 | 0 | 0 | 0 | 150 | 0 |
| 64 | 512 | 3734 | 122 | 70 | 68 | 31 | 49 | 0 |
| 64 | 1024 | 3787 | 121 | 79 | 74 | 39 | 32 | 0 |
| 64 | 2048 | 3539 | 120 | 82 | 77 | 27 | 41 | 0 |
| 128 | 0 | 0 | 117 | 74 | 70 | 41 | 35 | 0 |
| 128 | 256 | 2776 | 117 | 54 | 52 | 23 | 73 | 0 |
| 128 | 512 | 1948 | 86 | 45 | 44 | 15 | 90 | 0 |
| 128 | 1024 | 3911 | 125 | 68 | 67 | 34 | 48 | 0 |
| 128 | 2048 | 3440 | 124 | 63 | 61 | 42 | 45 | 0 |
| 256 | 0 | 0 | 120 | 75 | 72 | 35 | 40 | 0 |
| 256 | 256 | 3967 | 122 | 71 | 68 | 27 | 52 | 0 |
| 256 | 512 | 4181 | 123 | 71 | 68 | 43 | 36 | 0 |
| 256 | 1024 | 3503 | 122 | 71 | 70 | 35 | 44 | 0 |
| 256 | 2048 | 3466 | 133 | 57 | 56 | 14 | 79 | 0 |
| 512 | 0 | 0 | 120 | 83 | 81 | 38 | 29 | 0 |

### Measured compute

| Gold | Verdicts | SFT steps | SFT passes | C | GRPO batches | GRPO updates | GRPO passes | R |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0 | 172 | 32.00 | 3.3156 | 0 | 0 | 0.00 | 0.000 |
| 32 | 256 | 172 | 32.00 | 3.3156 | 163 | 228 | 15.02 | 35.967 |
| 32 | 512 | 172 | 32.00 | 3.3156 | 126 | 240 | 5.82 | 35.967 |
| 32 | 1024 | 172 | 32.00 | 3.3156 | 119 | 234 | 2.76 | 36.002 |
| 32 | 2048 | 172 | 32.00 | 3.3156 | 129 | 250 | 1.51 | 35.966 |
| 64 | 0 | 169 | 15.73 | 3.3153 | 0 | 0 | 0.00 | 0.000 |
| 64 | 256 | 169 | 15.73 | 3.3153 | 209 | 256 | 19.09 | 35.967 |
| 64 | 512 | 169 | 15.73 | 3.3153 | 158 | 264 | 7.29 | 35.972 |
| 64 | 1024 | 169 | 15.73 | 3.3153 | 160 | 260 | 3.70 | 35.975 |
| 64 | 2048 | 169 | 15.73 | 3.3153 | 150 | 280 | 1.73 | 36.028 |
| 128 | 0 | 166 | 7.71 | 3.3160 | 0 | 0 | 0.00 | 0.000 |
| 128 | 256 | 166 | 7.71 | 3.3160 | 117 | 230 | 10.84 | 35.985 |
| 128 | 512 | 166 | 7.71 | 3.3160 | 82 | 164 | 3.80 | 35.977 |
| 128 | 1024 | 166 | 7.71 | 3.3160 | 165 | 276 | 3.82 | 35.974 |
| 128 | 2048 | 166 | 7.71 | 3.3160 | 146 | 272 | 1.68 | 36.018 |
| 256 | 0 | 171 | 3.98 | 3.3163 | 0 | 0 | 0.00 | 0.000 |
| 256 | 256 | 171 | 3.98 | 3.3163 | 168 | 230 | 15.50 | 35.980 |
| 256 | 512 | 171 | 3.98 | 3.3163 | 177 | 234 | 8.17 | 35.969 |
| 256 | 1024 | 171 | 3.98 | 3.3163 | 149 | 256 | 3.42 | 35.973 |
| 256 | 2048 | 171 | 3.98 | 3.3163 | 147 | 274 | 1.69 | 35.974 |
| 512 | 0 | 172 | 2.00 | 3.3159 | 0 | 0 | 0.00 | 0.000 |

## Repeats on seed 137

| Gold FOL | New verdicts | GRPO visits | Correct | Faithful | Both | Qualified | Error | Pending |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0 | 0 | 96 | 61 | 57 | 21 | 68 | 0 |
| 32 | 512 | 3638 | 116 | 43 | 43 | 24 | 83 | 0 |
| 32 | 1024 | 2790 | 117 | 53 | 51 | 17 | 80 | 0 |
| 64 | 0 | 0 | 105 | 65 | 61 | 29 | 56 | 0 |
| 64 | 256 | 4026 | 124 | 62 | 59 | 24 | 64 | 0 |
| 64 | 1024 | 3186 | 106 | 61 | 59 | 12 | 77 | 0 |
| 128 | 0 | 0 | 114 | 72 | 68 | 34 | 44 | 0 |
| 128 | 2048 | 3320 | 116 | 74 | 70 | 37 | 39 | 0 |
| 256 | 0 | 0 | 118 | 75 | 72 | 40 | 35 | 0 |

### Measured compute

| Gold | Verdicts | SFT steps | SFT passes | C | GRPO batches | GRPO updates | GRPO passes | R |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0 | 162 | 30.22 | 3.3172 | 0 | 0 | 0.00 | 0.000 |
| 32 | 512 | 162 | 30.22 | 3.3172 | 154 | 264 | 7.11 | 35.965 |
| 32 | 1024 | 162 | 30.22 | 3.3172 | 118 | 232 | 2.72 | 35.981 |
| 64 | 0 | 161 | 14.94 | 3.3162 | 0 | 0 | 0.00 | 0.000 |
| 64 | 256 | 161 | 14.94 | 3.3162 | 170 | 264 | 15.73 | 35.964 |
| 64 | 1024 | 161 | 14.94 | 3.3162 | 136 | 256 | 3.11 | 35.972 |
| 128 | 0 | 165 | 7.66 | 3.3177 | 0 | 0 | 0.00 | 0.000 |
| 128 | 2048 | 165 | 7.66 | 3.3177 | 140 | 262 | 1.62 | 35.976 |
| 256 | 0 | 167 | 3.89 | 3.3164 | 0 | 0 | 0.00 | 0.000 |

## Repeats on seed 293

| Gold FOL | New verdicts | GRPO visits | Correct | Faithful | Both | Qualified | Error | Pending |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0 | 0 | 108 | 66 | 63 | 19 | 65 | 0 |
| 32 | 512 | 2644 | 99 | 52 | 52 | 10 | 88 | 0 |
| 32 | 1024 | 3358 | 122 | 64 | 62 | 24 | 62 | 0 |
| 64 | 0 | 0 | 108 | 61 | 59 | 31 | 58 | 0 |
| 64 | 256 | 3969 | 116 | 69 | 66 | 21 | 60 | 0 |
| 64 | 1024 | 3705 | 121 | — | — | — | — | 21 |
| 128 | 0 | 0 | 114 | 69 | 67 | 36 | 45 | 0 |
| 128 | 2048 | 3571 | 119 | — | — | — | — | 28 |
| 256 | 0 | 0 | 123 | 78 | 76 | 40 | 32 | 0 |

### Measured compute

| Gold | Verdicts | SFT steps | SFT passes | C | GRPO batches | GRPO updates | GRPO passes | R |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0 | 174 | 32.31 | 3.3159 | 0 | 0 | 0.00 | 0.000 |
| 32 | 512 | 174 | 32.31 | 3.3159 | 111 | 222 | 5.16 | 36.049 |
| 32 | 1024 | 174 | 32.31 | 3.3159 | 141 | 266 | 3.28 | 35.965 |
| 64 | 0 | 172 | 16.00 | 3.3152 | 0 | 0 | 0.00 | 0.000 |
| 64 | 256 | 172 | 16.00 | 3.3152 | 168 | 242 | 15.50 | 35.968 |
| 64 | 1024 | 172 | 16.00 | 3.3152 | 157 | 278 | 3.62 | 35.969 |
| 128 | 0 | 168 | 7.80 | 3.3178 | 0 | 0 | 0.00 | 0.000 |
| 128 | 2048 | 168 | 7.80 | 3.3178 | 151 | 260 | 1.74 | 35.969 |
| 256 | 0 | 169 | 3.92 | 3.3170 | 0 | 0 | 0.00 | 0.000 |

## Comparisons available for all three seeds

Deltas are the mean score changes in percentage points from SFT on the target number of translations. Hits count seeds that reach or exceed the target on the same seed. Simultaneous hits require both marginal scores to reach the target on that seed. The data draw and training randomness vary together.

| Gold FOL | Verdicts | SFT target | Δ accuracy | Δ faithfulness | Accuracy hits | Faithfulness hits | Simultaneous hits |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 512 | 32 | +4.7 | -8.0 | 2/3 | 0/3 | 0/3 |
| 32 | 512 | 64 | +2.2 | -8.9 | 2/3 | 0/3 | 0/3 |
| 32 | 512 | 128 | -4.2 | -15.1 | 1/3 | 0/3 | 0/3 |
| 32 | 512 | 256 | -7.8 | -18.0 | 0/3 | 0/3 | 0/3 |
| 32 | 1024 | 32 | +10.7 | -0.9 | 3/3 | 1/3 | 1/3 |
| 32 | 1024 | 64 | +8.2 | -1.8 | 3/3 | 2/3 | 2/3 |
| 32 | 1024 | 128 | +1.8 | -8.0 | 2/3 | 0/3 | 0/3 |
| 32 | 1024 | 256 | -1.8 | -10.9 | 0/3 | 0/3 | 0/3 |
| 64 | 256 | 64 | -5.8 | -12.4 | 2/3 | 1/3 | 1/3 |
| 64 | 256 | 128 | -12.2 | -18.7 | 2/3 | 1/3 | 1/3 |
| 64 | 256 | 256 | -15.8 | -21.6 | 1/3 | 0/3 | 0/3 |

## First observed match on the reviewed seed 73 grid

A simultaneous match requires a single checkpoint to reach both marginal baseline counts. A zero indicates that the smaller SFT baseline already clears the target. A blank result indicates no hit among reviewed budgets. The grid is adaptive and measured performance can fall after a hit.

| Start | Target | Correct | Faithful | Simultaneous | Largest reviewed |
|---:|---:|---:|---:|---:|---:|
| 32 | 64 | 256 | 1024 | 1024 | 2048 |
| 32 | 128 | 256 |   |   | 2048 |
| 32 | 256 | 2048 |   |   | 2048 |
| 32 | 512 | 2048 |   |   | 2048 |
| 64 | 128 | 512 | 1024 | 1024 | 2048 |
| 64 | 256 | 512 | 1024 | 1024 | 2048 |
| 64 | 512 | 512 |   |   | 2048 |
| 128 | 256 | 1024 |   |   | 2048 |
| 128 | 512 | 1024 |   |   | 2048 |
| 256 | 512 | 0 |   |   | 2048 |
