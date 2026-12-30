# ProverQA one-pass pilot

**Superseded pilot.** Both the training cost and number of labels changed. See the [fixed-compute study](../substitution_fixed/PROGRESS.md) for the controlled comparison.

Each policy translates the same 150 English development questions. Correct compares the raw solver verdict with the source. Faithful requires every English assertion and the query to survive. Both counts questions meeting both conditions. A dash means scoring is pending.

[All generations](translations.csv) · [Training audit](training.csv) · [Crossings](crossings.csv) · [Paired differences](paired.csv) · [Protocol](../../supervision/SUBSTITUTION.md)

## Seed 73

| Gold FOL | New verdicts | GRPO visits | Correct | Faithful | Both | Qualified | Error | Pending |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0 | 0 | 102 | 59 | 57 | 30 | 61 | 0 |
| 32 | 256 | 256 | 105 | 57 | 56 | 24 | 69 | 0 |
| 32 | 512 | 512 | 107 | 67 | 64 | 27 | 56 | 0 |
| 32 | 1024 | 1024 | 120 | 63 | 61 | 35 | 52 | 0 |
| 32 | 2048 | 2048 | 115 | 66 | 63 | 25 | 59 | 0 |
| 64 | 0 | 0 | 104 | 58 | 54 | 27 | 65 | 0 |
| 64 | 256 | 256 | 111 | 66 | 64 | 29 | 55 | 0 |
| 64 | 512 | 512 | 114 | 69 | 64 | 31 | 50 | 0 |
| 64 | 1024 | 1024 | 113 | 63 | 61 | 27 | 60 | 0 |
| 64 | 2048 | 2048 | 121 | 64 | 62 | 27 | 59 | 0 |
| 128 | 0 | 0 | 106 | 60 | 59 | 33 | 57 | 0 |
| 128 | 256 | 256 | 116 | 61 | 58 | 29 | 60 | 0 |
| 128 | 512 | 512 | 109 | 62 | 59 | 33 | 55 | 0 |
| 128 | 1024 | 1024 | 111 | 60 | 58 | 33 | 57 | 0 |
| 256 | 0 | 0 | 119 | 73 | 70 | 40 | 37 | 0 |
| 256 | 256 | 256 | 119 | 77 | 74 | 37 | 36 | 0 |
| 256 | 512 | 512 | 107 | 60 | 58 | 25 | 65 | 0 |
| 256 | 1024 | 1024 | 123 | 78 | 76 | 34 | 38 | 0 |
| 512 | 0 | 0 | 120 | 83 | 81 | 38 | 29 | 0 |

## First observed match on the reviewed seed 73 grid

A simultaneous match requires a single checkpoint to reach both marginal baseline counts. A zero indicates that the smaller SFT baseline already clears the target. A blank result indicates no hit among reviewed budgets. The grid is adaptive and measured performance can fall after a hit.

| Start | Target | Correct | Faithful | Simultaneous | Largest reviewed |
|---:|---:|---:|---:|---:|---:|
| 32 | 64 | 256 | 0 | 512 | 2048 |
| 32 | 128 | 512 | 512 | 512 | 2048 |
| 32 | 256 | 1024 |   |   | 2048 |
| 32 | 512 | 1024 |   |   | 2048 |
| 64 | 128 | 256 | 256 | 256 | 2048 |
| 64 | 256 | 2048 |   |   | 2048 |
| 64 | 512 | 2048 |   |   | 2048 |
| 128 | 256 |   |   |   | 1024 |
| 128 | 512 |   |   |   | 1024 |
| 256 | 512 | 1024 |   |   | 1024 |
