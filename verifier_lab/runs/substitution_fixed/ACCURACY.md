# ProverQA development accuracy during post-training

[GRPO curves](accuracy_curves.png) · [SFT curves](accuracy_sft.png) · [All measured checkpoints](accuracy_points.csv) · [Endpoint faithfulness](PROGRESS.md)

Values count correct solver verdicts out of **150**. Each model greedily translates the same questions. An invalid or inconsistent formula earns zero. For SFT, the starting score comes from the frozen base model. For GRPO, the starting score comes from the corresponding SFT endpoint. Percentages refer to estimated compute within the current stage. The recorded fractions can differ slightly from the column headings.

The label count gives the available pool size. The **Seen** column counts distinct questions actually presented by the halfway checkpoint in the current stage. An empty cell marked with a dash has no evaluation. Intermediate scores are diagnostic and have no effect on the final checkpoint.

## Main grid on seed 73

[Figure](accuracy_curves.png) · [PDF](accuracy_curves.pdf)

| Gold | Verdicts | Stage | 0% | 50% | 100% | Seen at half | End − half |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0 | SFT | 7 | 100 | 101 | 32 | +1 |
| 64 | 0 | SFT | 7 | 106 | 103 | 64 | -3 |
| 128 | 0 | SFT | 7 | 116 | 117 | 128 | +1 |
| 256 | 0 | SFT | 7 | 120 | 120 | 256 | +0 |
| 512 | 0 | SFT | 7 | 118 | 120 | 512 | +2 |
| 32 | 256 | GRPO | 101 | 118 | 117 | 256 | -1 |
| 32 | 512 | GRPO | 101 | 103 | 111 | 512 | +8 |
| 32 | 1,024 | GRPO | 101 | 115 | 114 | 1,024 | -1 |
| 32 | 2,048 | GRPO | 101 | 109 | 121 | 1,488 | +12 |
| 64 | 256 | GRPO | 103 | 115 | 50 | 256 | -65 |
| 64 | 512 | GRPO | 103 | 115 | 122 | 512 | +7 |
| 64 | 1,024 | GRPO | 103 | 116 | 121 | 1,024 | +5 |
| 64 | 2,048 | GRPO | 103 | 118 | 120 | 1,632 | +2 |
| 128 | 256 | GRPO | 117 | 115 | 117 | 256 | +2 |
| 128 | 512 | GRPO | 117 | 80 | 86 | 512 | +6 |
| 128 | 1,024 | GRPO | 117 | 120 | 125 | 1,024 | +5 |
| 128 | 2,048 | GRPO | 117 | 128 | 124 | 1,560 | -4 |
| 256 | 256 | GRPO | 120 | 125 | 122 | 256 | -3 |
| 256 | 512 | GRPO | 120 | 121 | 123 | 512 | +2 |
| 256 | 1,024 | GRPO | 120 | 115 | 122 | 1,024 | +7 |
| 256 | 2,048 | GRPO | 120 | 130 | 133 | 1,584 | +3 |

## Repeat on seed 137

[Figure](accuracy_repeats.png) · [PDF](accuracy_repeats.pdf)

| Gold | Verdicts | Stage | 0% | 50% | 100% | Seen at half | End − half |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0 | SFT | 7 | 96 | 96 | 32 | +0 |
| 64 | 0 | SFT | 7 | 107 | 105 | 64 | -2 |
| 128 | 0 | SFT | 7 | 117 | 114 | 128 | -3 |
| 256 | 0 | SFT | 7 | 110 | 118 | 256 | +8 |
| 32 | 512 | GRPO | 96 | 118 | 116 | 512 | -2 |
| 32 | 1,024 | GRPO | 96 | 110 | 117 | 1,024 | +7 |
| 64 | 256 | GRPO | 105 | 115 | 124 | 256 | +9 |
| 64 | 1,024 | GRPO | 105 | 115 | 106 | 1,024 | -9 |
| 128 | 2,048 | GRPO | 114 | 120 | 116 | 1,488 | -4 |

## Repeat on seed 293

[Figure](accuracy_repeats.png) · [PDF](accuracy_repeats.pdf)

| Gold | Verdicts | Stage | 0% | 25% | 50% | 75% | 100% | Seen at half | End − half |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0 | SFT | 7 | 102 | 104 | 107 | 108 | 32 | +4 |
| 64 | 0 | SFT | 7 | 101 | 105 | 109 | 108 | 64 | +3 |
| 128 | 0 | SFT | 7 | 112 | 112 | 113 | 114 | 128 | +2 |
| 256 | 0 | SFT | 7 | 112 | 118 | 119 | 123 | 256 | +5 |
| 32 | 512 | GRPO | 108 | 109 | 108 | 103 | 99 | 512 | -9 |
| 32 | 1,024 | GRPO | 108 | 108 | 117 | 122 | 122 | 1,024 | +5 |
| 64 | 256 | GRPO | 108 | 117 | 117 | 117 | 116 | 256 | -1 |
| 64 | 1,024 | GRPO | 108 | 117 | 118 | 119 | 121 | 1,024 | +3 |
| 128 | 2,048 | GRPO | 114 | 115 | 116 | 117 | 119 | 1,536 | +3 |

The CSV also includes the exact compute fraction, visits, optimizer updates, question-level gains and losses relative to the preceding recorded point, invalid and inconsistent counts, token-limit hits, and parseable outputs with a copy of the query among the premises.
