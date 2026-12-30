# Reproduce the ProverQA gold FOL and verdict experiments

This guide covers the 39 completed endpoints in [the fixed-budget results](runs/substitution_fixed/PROGRESS.md). The published numbers are development scores on the same 150 questions. The [configuration for every run](runs/substitution_fixed/) and the [training audit](runs/substitution_fixed/training.csv) contain actual steps, token counts, visits and compute. For the earlier three-dataset studies, see [earlier experiments](#earlier-experiments).

## Verify the saved numbers on CPU

Run from the repository root on Linux. The verification script uses the Python standard library and reads the saved artifacts. It checks the file hashes, split separation, training pools, compute tolerances and all stored development scores against the generations and recorded judgments.

```bash
cd verifier_lab
python3 release.py verify
```

Expect **4,325 training IDs, 97 evaluated policies including intermediates, 39 endpoints and 360,356 sampled GRPO responses**. The main grid has 21 fully reviewed endpoints. Of 18 repeats, 16 have complete faithfulness reviews. The remaining 21 and 28 items belong to seed 293 at 64 + 1,024 and 128 + 2,048 respectively. Their verdict scores are available. [Pending translations](runs/substitution_fixed/pending.json) have no final faithfulness label. The [quarterly faithfulness file](runs/substitution_fixed/quarters_points.csv) covers the seven seed-293 runs reviewed at that stage. The [accuracy file](runs/substitution_fixed/accuracy_points.csv) includes all nine.

For example, on seed 73, SFT with 512 translations has 120 correct verdicts, 83 strictly faithful translations and 81 examples satisfying both criteria out of 150. The [individual judgments](runs/substitution_fixed/translations.csv) include English, generated FOL, solver predictions, source verdicts and review notes.

The main data, scores, training histories and per-checkpoint development generations are ordinary files in the checkout. To recover the compressed material at its original paths, use one of these commands in the checkout.

```bash
python3 release.py restore rollouts-s73 rollouts-s137 rollouts-s293
python3 release.py restore all
```

The first command restores the 26 fixed-budget rollout files. The second adds all supplementary datasets, earlier runs and research logs. The script verifies every member and refuses to replace a different local file. Each [archive](bundles/) has an inventory of paths and SHA-256 hashes. The [checkpoint inventory](bundles/checkpoints.sha256) identifies the original weights and optimizer states, which are omitted. No archive is required to train the fixed-budget experiment.

## Prepare a separate training directory

Use a new directory outside the checkout so the archived `done.json` and `evaluation.json` files cannot cause training to be skipped. Start from `verifier_lab/`.

```bash
work="$HOME/proverqa-replay"
python3 release.py prepare "$work"
cd "$work"
python3.13 -m venv .venv
source env.sh
python -m pip install -r requirements.txt
python fetch_model.py Qwen/Qwen3-1.7B
bash reproduce_fixed.sh preflight
```

The reference environment used Linux, Python 3.13.13, PyTorch 2.11.0 with CUDA 13.0, Transformers 4.57.6, PEFT 0.18.0 and one 96 GB RTX PRO 6000 Blackwell Max-Q. Use a CUDA-enabled PyTorch build compatible with the host driver. The decoder uses BF16, SDPA, a static KV cache and CUDA graphs. It expects one visible GPU. The shell respects the scheduler's `CUDA_VISIBLE_DEVICES` setting. Fetching the public student requires internet access or a pre-staged copy of the pinned model directory, including `revision.json`. The training code reads local files.

Preflight loads the tokenizer, checks the model revision and review inputs, and regenerates all three designs. It byte-compares the designs with `reference-designs/s{seed}.json` from the published study. The preflight prints schedules for all five gold sizes on every seed. Training uses the 512-gold schedule on seed 73 only. No model weights are loaded by preflight.

## Train and score

Continue in the new directory. The full training command runs the 39 endpoints sequentially on one GPU. It evaluates the endpoints, the saved intermediate policies and the frozen base. No OPD or exploratory midpoint jobs run.

```bash
source env.sh
set -o pipefail
bash reproduce_fixed.sh train 2>&1 | tee logs/reproduction.log
bash reproduce_fixed.sh score 2>&1 | tee logs/scoring.log
```

The launcher checks for a `STOP` file between batches. A repeat launch verifies completed stages and restarts incomplete work. Retain the newly trained adapters through scoring. The full training audit compares their hashes and parameter changes. See [the protocol](supervision/SUBSTITUTION_FIXED.md) and [FLOP estimator](supervision/flops.py).

For a smaller run, the following commands train all five seed-73 starts and evaluate **one** continuation. They use the same workspace, inputs and checkpoint schedule as the full launcher.

```bash
source env.sh
export FIXED_CR=1 REPLAY_INTERVALS=1
python -m supervision.substitution_fixed_sft --seed 73
python -m supervision.substitution_matched --seed 73 --jobs 64.1024
python -m supervision.substitution_checkpoints --base --seeds 73
bash reproduce_fixed.sh score
```

### Model and data

- Use **Qwen/Qwen3-1.7B** at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` from [revisions.json](revisions.json). Thinking is disabled. The prompt uses the schema in [benchmark.py](supervision/benchmark.py). Both stages use the same frozen BF16 backbone with FP32 LoRA, rank 16, alpha 32, dropout 0 and no bias. Target q, k, v, o, gate, up and down projections. Use fused AdamW and gradient norm clipping at 1.
- The [screened training split](data/proverqa_release_v1/train/) contains 925 original and 3,400 ProverGen records. Join `prompts.jsonl`, `fol.jsonl` and `verdicts.jsonl` by `id`. This version includes both post-audit edits. The full 6,050-row candidate training bank includes excluded items. The [data report](supervision/PROVERQA_EXPANDED.md) describes FOL reconstruction, screening bias and caveats. Earlier cleaned data for all three tasks are in [autoformalization-clean-names.zip](data/autoformalization-clean-names.zip).
- [Frozen development prompts](data/supervision_baseverb_v2/proverqa/dev/prompts.jsonl) use the original ordering procedure. [Source verdicts](data/proverqa_expanded_v1/dev/verdicts.jsonl) determine accuracy. The rechecked formulas and English alignment support the analysis. Reserve the 300 test questions. They are absent from the prepared training directory.
- Per seed, 512 original questions are interleaved across the three difficulties and all 512 are excluded from the verdict pool. Every smaller SFT set is a prefix of the same gold sequence. Every verdict set is a prefix of a separate shuffle of the remaining 3,813 questions. The exact ordered IDs, per-question costs and SFT schedules are frozen for [73](runs/substitution_fixed/s73/design.json), [137](runs/substitution_fixed/s137/design.json) and [293](runs/substitution_fixed/s293/design.json).

### Training settings

| Seeds | Gold FOL for SFT | Additional verdicts per GRPO continuation | Endpoints |
|---|---|---|---|
| 73 | 32, 64, 128, 256, 512 | Cross each of 32, 64, 128 and 256 with 256, 512, 1,024 and 2,048 | 5 + 16 |
| 137 and 293 | 32, 64, 128, 256 | Pairs (32, 512), (32, 1,024), (64, 256), (64, 1,024), (128, 2,048) | 4 + 5 per seed |

- **SFT** spends C = 3,315,859,551,944,704 estimated model FLOPs within 0.1%. Mask prompt tokens and supervise the gold premises, query and EOS. Shuffle without replacement on each pass. Use batches of five or six questions. The learning rate at zero-based update `i` is `1.6e-4 * (1 - 0.8 * i / (1.5 * steps))`. The original 512-gold run reused a two-pass adapter. A fresh directory fits the same schedule from the pinned base.
- **GRPO** adds R = 36,000,000,000,000,000 estimated model FLOPs within 1%. Load the matching SFT adapter independently for every verdict budget with a new optimizer. Each batch starts with up to 24 questions and tapers near the budget. Generate four samples per prompt with temperature 0.8, full-vocabulary sampling and a 768-token cap. A correct solver verdict earns 1. Everything else earns 0. Gold FOL never enters this stage's training examples or rewards. Normalize rewards within group using population standard deviation plus `1e-6`. Use two inner updates on batches with variable rewards, ratio clipping to [0.8, 1.2] and learning rate `1e-4 * (1 - 0.8 * spent / R)`. Constant groups contribute no gradient. All sampled tokens count toward R.
- **Compute interpretation** is stage-specific. The SFT-only endpoints cost C, the continuations cost C + R. Passes and optimizer steps are outcomes of the schedules. Numerical differences across hardware can change sampled trajectories, the number of steps and final scores. Compare identities, budgets and outcomes separately.
- **Checkpoint intervals** follow the original jobs when `REPLAY_INTERVALS=1`. Seeds 73 and 137 save the nearest halfway SFT step and the first GRPO batch crossing half of R. Seed 293 saves the first batch crossing each quarter of stage compute. The wrapper enables these settings automatically.

A concrete example is [the 64-gold SFT recipe](runs/substitution_fixed/s73/n64/sft/recipe.json) and [the 1,024-verdict continuation](runs/substitution_fixed/s73/n64/v1024/recipe.json). Each directory includes the PEFT configuration, optimizer history, observed FLOPs and greedy outputs. The [saved pre-run plan](runs/substitution_fixed/s73/n64/v1024/plan.json) gives the stopping parameters. Use the budget rule during retraining. The recorded rollout lengths and update counts describe that particular execution.

## Evaluation and review

Greedily translate the same 150 development questions, 50 per difficulty. Verdict accuracy counts agreement between the solver output and the supplied True, False or Unknown label. Invalid or inconsistent outputs receive zero. The audit independently checks valid verdicts with Z3. **Faithfulness** requires every English premise and the query to retain their meaning. Qualified, ambiguous and erroneous translations earn zero strict credit. The [rubric](paper/curves/faithfulness_512.md) explains the distinction.

The scoring command writes `runs/substitution_fixed/summary.csv`, `translations.csv`, `accuracy_points.csv`, `training.csv`, `PROGRESS.md` and review queues under the same directory. Exact earlier judgments and recorded error witnesses can be reused. New outputs can require new English review. A pending decision leaves the endpoint faithfulness score blank. Keep those judgments separate from verdict accuracy.

For each remaining endpoint in `pending.json`, read the full English and FOL, then append the `id`, `text_sha256`, `reading` and `reading_note` to `paper/faithfulness/substitution.tsv`. Use `faithful`, `qualified` or `error`. Run the scoring command again. Resolve `half_pending.json` the same way. After endpoint and halfway reviews finish, generate the fully reviewed comparison figures from the complete grid.

```bash
source env.sh
export FIXED_CR=1
python -m paper.faithfulness.substitution_stages
python -m paper.faithfulness.substitution_stage_plot
python -m paper.faithfulness.substitution_stages --seed 293
```

Resolve any new `stages_pending.json` or `quarters_pending.json` reviews using the same rubric and rerun the relevant commands. The [review notes](paper/faithfulness/) and raw output CSVs are included so reviewers can inspect earlier decisions. Individual faithfulness ratings involve judgment and are not a deterministic solver metric.

## Weights & Biases

[log_wandb.py](log_wandb.py) exports the scored runs after training. The default preview requires no account. It reports one run per endpoint with training curves, stage progress, measured development accuracies, compute and complete faithfulness scores. It omits unresolved faithfulness values. The exporter passes numeric metrics and selected configuration fields to W&B. It does not upload prompts, generated text, datasets or weights as artifacts.

```bash
python log_wandb.py --only s73.n64.v1024
python -m pip install wandb==0.26.1
python log_wandb.py --mode offline --entity TEAM --project PROJECT --group REPLAY_ID --only s73.n64.v1024
```

For a shared project, substitute the agreed team, project and a unique group for the reproduction. Authenticate with the collaborator's own W&B account using `wandb login`. The following command explicitly sends all scored runs. Use `--only` to limit the selection. A new invocation creates new W&B runs.

```bash
python log_wandb.py --mode online --entity TEAM --project PROJECT --group REPLAY_ID
```

## Earlier experiments

Restore the historical files with `python3 release.py restore all` in the checkout. Earlier families have their own designs, evaluation sets and model recipes. Use separate working directories and rebuild the prerequisites in the linked protocols in order. The primary fixed-budget command above only runs the 39 specified endpoints.

| Study | Configuration and procedure | Stored results |
|---|---|---|
| Three-dataset SFT, GRPO, OPD | [Original study](supervision/README.md) with the student and the pinned Qwen3-4B teacher for OPD | [Matched FLOPs](runs/flops/s73/comparison.md) |
| 192 cleaned examples | [Name cleanup](supervision/CLEAN.md), [SFT and GRPO](paper/faithfulness/CLEAN.md), [learning rates](paper/faithfulness/ALLOCATION_LR.md), [verdict reward](paper/faithfulness/VERDICT.md) | [Verification](paper/faithfulness/VERIFY_CLEAN.md) |
| Per-dataset SFT | [Separate data sizes](paper/faithfulness/SOLO.md), [fixed budgets](paper/faithfulness/FIXED_SFT.md), [ProverQA checkpoints](paper/faithfulness/PROVER_CURVE.md) | [SFT scores](runs/fixed_sft/s73/PROGRESS.md) |
| Expanded ProverQA and verdict pilots | [Data generation](supervision/PROVERQA_EXPANDED.md), [verdict curve](paper/faithfulness/VERDICT_CURVE.md), [one-pass pilot](supervision/SUBSTITUTION.md) | [First curve](runs/verdict_curve/s73/PROGRESS.md), [one-pass results](runs/substitution/PROGRESS.md) |

For a CPU check of the saved endpoint table after installing the Python dependencies, run `FIXED_CR=1 python -m paper.faithfulness.substitution` and then `FIXED_CR=1 python -m paper.faithfulness.substitution_report` in a disposable copy of the checkout. These commands rebuild the CSVs from the saved generations and judgments. The full parameter audit requires retrained adapters.
