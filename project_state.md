# ProverQA project state

Updated 30 December 2026 · [Code and data](verifier_lab/) · [Reproduction guide](verifier_lab/REPRODUCE.md) · [W&B project](https://wandb.ai/hantao-research/rl_data)

**Current assignment** — No new training runs are assigned. All 39 original runs finished, and nine settings have results for all three seeds.

**Open decisions** — We are considering repeating the 512-gold baseline on seeds 137 and 293, expanding the verdict budgets and measuring each quarter of training on all seeds.

**For collaborators** — Read [the experiment instructions](AGENTS.md), use the [fixed-budget protocol](verifier_lab/supervision/SUBSTITUTION_FIXED.md) and [log new results to W&B](#log-a-reproduction-to-wb). GitHub holds the shared plan and reviewed conclusions. W&B holds the metrics and histories for new experiments.

## What we are testing

How many additional verdict labels let a model trained with fewer gold first-order logic (FOL) translations match a larger supervised model? A match requires the same final model to reach the reference on **both** verdict accuracy and strict translation faithfulness. Compare verdict pool sizes at fixed gold count and fixed GRPO compute.

**Current finding.** With 64 gold translations and 1,024 verdicts, mean accuracy reached 77.3% versus 76.7% for 128 gold alone. Faithfulness was 46.7% versus 47.8%. With 128 gold and 2,048 verdicts, the gaps to 256 gold alone were −0.4 and −2.2 percentage points. None of the five repeated GRPO settings matched a larger repeated SFT baseline on both means. This is a descriptive result on development data. Three seeds and a partial grid do not establish a general exchange rate.

## Completed experiments

There are 39 training endpoints, comprising 13 SFT models and 26 GRPO continuations. Seed 73 covers 21 settings. Seeds 137 and 293 each cover nine. The table uses only the nine settings observed on all three seeds, with equal seed weights. Values are percentages, shown as mean ± sample standard deviation. Zero verdicts means SFT alone.

| Gold FOL | Extra verdicts | Verdict accuracy | Strict faithfulness | Both on one question |
|---:|---:|---:|---:|---:|
| 32 | 0 | 67.8 ± 4.0 | 40.7 ± 3.3 | 39.1 ± 2.5 |
| 32 | 512 | 72.4 ± 5.8 | 32.7 ± 3.5 | 32.2 ± 3.2 |
| 32 | 1,024 | 78.4 ± 2.7 | 39.8 ± 3.9 | 38.4 ± 3.9 |
| 64 | 0 | 70.2 ± 1.7 | 41.6 ± 1.5 | 39.8 ± 0.8 |
| 64 | 256 | 64.4 ± 27.1 | 29.1 ± 25.3 | 27.8 ± 24.2 |
| 64 | 1,024 | 77.3 ± 5.8 | 46.7 ± 6.0 | 44.2 ± 5.0 |
| 128 | 0 | 76.7 ± 1.2 | 47.8 ± 1.7 | 45.6 ± 1.0 |
| 128 | 2,048 | 79.8 ± 2.7 | 48.4 ± 6.0 | 46.2 ± 5.3 |
| 256 | 0 | 80.2 ± 1.7 | 50.7 ± 1.2 | 48.9 ± 1.5 |

- **512 gold has one seed.** Seed 73 reached 120/150 correct verdicts (80.0%) and 83/150 faithful translations (55.3%). Keep it separate from the three-seed comparisons.
- **Seed variability matters.** With 64 gold and 256 verdicts, accuracy was 33.3%, 82.7% and 77.3% for seeds 73, 137 and 293 respectively. All three are included.
- **Shared checkpoints** cover the beginning, midpoint and end of each stage. Only seed 293 has 25% and 75% measurements across the nine settings. No missing values were interpolated.

<details>
<summary>Per-seed endpoint counts and review history</summary>

Each cell gives correct verdicts / faithful translations / questions satisfying both, out of 150. The table above averages the three seed percentages with equal weights.

| Gold FOL | Extra verdicts | Seed 73 | Seed 137 | Seed 293 |
|---:|---:|---:|---:|---:|
| 32 | 0 | 101/56/56 | 96/61/57 | 108/66/63 |
| 32 | 512 | 111/52/50 | 116/43/43 | 99/52/52 |
| 32 | 1,024 | 114/62/60 | 117/53/51 | 122/64/62 |
| 64 | 0 | 103/61/59 | 105/65/61 | 108/61/59 |
| 64 | 256 | 50/0/0 | 124/62/59 | 116/69/66 |
| 64 | 1,024 | 121/79/74 | 106/61/59 | 121/70/66 |
| 128 | 0 | 117/74/70 | 114/72/68 | 114/69/67 |
| 128 | 2,048 | 124/63/61 | 116/74/70 | 119/81/77 |
| 256 | 0 | 120/75/72 | 118/75/72 | 123/78/76 |

The [archived scores](verifier_lab/runs/substitution_fixed/summary.csv) at [fe6be06](https://github.com/hantaoyu-theory/amazon_internship/commit/fe6be065e711cfae7a4ff75fcb7963c33e5742d0) predate the final review of 49 translations. The two affected seed-293 runs are 64 + 1,024 (21 reviews) and 128 + 2,048 (28 reviews). The counts here include those completed reviews. The archive verifier and logger still report those items as pending on the original checkout. Use fresh reviews for new outputs.

</details>

## Setup for replication

Use protocol `fixed-c-r-v1`. All experiment paths below are relative to [verifier_lab](verifier_lab/).

- Use `Qwen/Qwen3-1.7B` at revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, thinking disabled, a frozen BF16 backbone and FP32 LoRA with rank 16, alpha 32 and zero dropout.
- Use the [screened training release](verifier_lab/data/proverqa_release_v1/train/). Join prompts, formulas and verdicts by `id`. Of 6,050 candidates, 4,325 passed screening. Per seed, reserve 512 original questions for nested SFT subsets. Draw nested verdict pools from a separate shuffle of the remaining 3,813 questions. Preserve the order in `runs/substitution_fixed/s<seed>/design.json`.
- SFT masks prompt tokens and trains on gold premises, query and EOS. Each model spends about 3.316 × 10¹⁵ estimated model FLOPs. Each GRPO run starts independently at its matching SFT endpoint and adds 3.6 × 10¹⁶ FLOPs. SFT and SFT + GRPO therefore have different total compute.
- GRPO samples four translations per question at temperature 0.8, up to 768 tokens. Reward is 1 for a matching solver verdict and 0 otherwise. No gold FOL enters GRPO. The starting learning rates are 1.6 × 10⁻⁴ for SFT and 10⁻⁴ for GRPO. See the [training and evaluation instructions](verifier_lab/REPRODUCE.md) for schedules and exact commands.
- Generate one greedy translation per question on the same 150 development questions, 50 per difficulty. Reserve the 300 test questions. A strict pass requires all premises and the query to preserve their English meaning. Qualified, erroneous and invalid translations receive zero. AI review has no independent human validation. The joint metric counts questions where both the solver verdict and the translation pass.

## Log a reproduction to W&B

Use [the exporter](verifier_lab/log_wandb.py) **after scoring**. It uploads training curves, compute and development metrics once per selected endpoint. It does not stream during training. The target is [hantao-research/rl_data](https://wandb.ai/hantao-research/rl_data). Each collaborator uses their own W&B account with write access to this project.

1. Start from an up-to-date checkout. From its root, record the source commit. Verify the archive and prepare a fresh working directory. This step runs on CPU.

```bash
export SOURCE_SHA="$(git rev-parse HEAD)"
cd verifier_lab
python3 release.py verify
export WORK="$HOME/proverqa-replay-$(date -u +%Y%m%dT%H%M%SZ)"
python3 release.py prepare "$WORK"
cd "$WORK"
```

2. In the prepared directory, follow [environment setup](verifier_lab/REPRODUCE.md#prepare-a-separate-training-directory) starting at virtual environment creation. Run preflight, train only the assigned settings, then run `bash reproduce_fixed.sh score`. Preserve this directory and the source commit for the whole batch.
3. Preview the new metrics in the prepared directory. Replace the example run name with the assigned completed endpoint IDs. Names follow `s<seed>.n<gold>.sft` or `s<seed>.n<gold>.v<verdicts>`. Set `SOURCE_SHA` to the original commit if you opened a new shell.

```bash
cd "$WORK"
source env.sh
python -m pip install wandb==0.26.1
RUNS=(s73.n64.v1024)
python log_wandb.py --only "${RUNS[@]}"
```

4. Check the preview against the new summary. Use one unique group per reproduction batch. Run the online command once for the selected endpoints. Repeating it creates duplicate runs. Authenticate through the W&B login prompt and keep credentials out of the repository.

```bash
WANDB_MODE=online wandb login
GROUP="proverqa-${SOURCE_SHA:0:12}-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$GROUP"
test -d reference-designs && test -n "$SOURCE_SHA" && \
  WANDB_MODE=online python log_wandb.py --mode online \
    --entity hantao-research --project rl_data \
    --group "$GROUP" --only "${RUNS[@]}"
```

5. Confirm the run names and group in W&B. Compare `dev/accuracy`, `dev/faithfulness` and `dev/both` as fractions on 150 questions. When `dev/pending` is positive, the exporter omits the last two scores. Report the group and run links, source commit, settings, actual compute, incomplete reviews and any deviations to the researcher. Never upload the archived endpoints as a fresh reproduction.

## Maintaining this file

Update this file on `main` when a decision changes, a batch is assigned or results are reviewed. For a new assignment, record the run IDs, seeds, data sizes, compute budget and requested checkpoints. For a completed batch, record its W&B group, source commit, scores and remaining review work. Keep historical results distinguishable from new runs and identify which seeds support each comparison.
