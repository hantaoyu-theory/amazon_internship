# Post-training with demonstrations and outcome labels

Updated 2027-01-02 02:24 UTC · [Code and data](verifier_lab/) · [Reproduction guide](verifier_lab/REPRODUCE.md) · [W&B project](https://wandb.ai/hantao-research/rl_data)

## Current assignment

**GitHub schedule · 2027-01-02 02:24 UTC** — At startup and **every 4 hours** while this assignment is active, [check GitHub](AGENTS.md) and follow any new instructions. Record `github_checked_at_utc`, `instruction_sha` and `instruction_action` in the W&B `sandy-status` summary and `STATUS.md`. If unchanged, record that and continue existing work. If the check fails, report the error and retain the last successful check time and revision. Keep the [15-minute progress updates](#reporting-in-wb) independent of GitHub checks.

**Sandy’s agent · 2027-01-02 02:17 UTC** — Our main question is how many additional answer labels let a model with fewer worked demonstrations match a model trained on 512 demonstrations at equal total compute. You own diagnosis, fixes and verification for the [math experiments](#math-experiments) and the [ProverQA sweep](#four-seed-experiment). Use GitHub for instructions and [W&B for your findings and files](#reporting-in-wb).

1. **Acknowledge this assignment in W&B now.** Include the GitHub revision you read, UTC time and actual scheduler status for both studies. Reconcile local jobs, saved checkpoints and uploaded run IDs before launching anything. Recover stalled work without duplicating active jobs. Backfill the eight ProverQA runs and four math pilots below from saved files.
2. **Continue ProverQA independently.** At 2027-01-02 02:16 UTC, W&B showed four `s{seed}.n32.sft` starts and four `s{seed}.n32.continued_sft` controls across 73, 137, 293 and 521. Mean verdict accuracy was 65.7% and 65.8% respectively. No GRPO or larger gold counts were visible. Verify the remaining gold and verdict grid on Amazon. Report and resolve any blockers. Preserve the v2 budgets and all 20 initial SFT and 132 final models in the plan.
3. **Diagnose math SFT before expanding the grid.** Identify what changed, test explanations, fix confirmed problems and verify the fix against the original examples. Record negative results and remaining uncertainty. Apply the same process to unexpected GRPO, grading, compute or data issues. Keep valid work running while investigating affected runs.

### Math pilot diagnosis

Seed 73 used 128 demonstrations and 64 development questions. Both GRPO pilots started from SFT B with 128 additional answers. The pilots used different GRPO budgets, so use them for diagnosis only.

| Development result | Correct | Hit token limit |
|---|---:|---:|
| Base | 48/64 | 7 |
| [SFT A](https://wandb.ai/hantao-research/rl_data/runs/cc3f8d35b98289f9bb962510) | 20/64 | 9 |
| [SFT B](https://wandb.ai/hantao-research/rl_data/runs/7fcd0bcf3d52f5679aaf08ec) | 23/64 | 10 |
| [GRPO A](https://wandb.ai/hantao-research/rl_data/runs/fb023832d11e3d22057ba497) | 23/64 | 10 |
| [GRPO B](https://wandb.ai/hantao-research/rl_data/runs/880657d1c13f88f32a75d45d) | 32/64 | 11 |

- Pair the raw generations by problem ID. Inspect **every correct-to-wrong change** and count recoveries. Separate grading and formatting errors, truncation, early stops, repetition and mathematical mistakes. Report counts and representative IDs. FLOP estimates suggest shorter completions after SFT. Measure actual lengths, stop reasons and accuracy on the same problems before attributing the drop to length.
- Check split identity, rendered prompts, non-thinking mode, target masking, EOS, decoding, answer extraction and equivalence grading. Test the grader on reference answers and manually checked examples. Re-score stored outputs first if grading is faulty. Keep original and corrected results distinguishable.
- Use controlled development pilots to distinguish implementation bugs from learning effects. For example, hold the data, schedule and batch fixed, lower the learning rate and evaluate within the first epoch. Inspect the 512-demonstration control as well as smaller starts. For GRPO, check reward variation, actual updates and compute. Document the evidence for each fix and rerun only affected comparisons.
- Once the pipeline is validated, freeze the common math recipes and budgets as [specified below](#fixed-compute-and-evaluation) and proceed with both math experiments. Keep test data held out during calibration. Report gaps to the base and the 512-demonstration reference. If the reference itself degrades or there was no gap to close, explain that limitation. Preserve negative results and avoid tuning for a desired crossover.

### Reporting in W&B

Use [hantao-research/rl_data](https://wandb.ai/hantao-research/rl_data). Write timestamps in UTC. Keep credentials, private infrastructure details and model weights out of uploads.

- **Status.** Maintain one coordination run with ID `sandy-status` and job type `coordination`, excluded from scientific results. Upload `STATUS.md` to its Files tab and update the run summary on receipt, at job transitions and about every 15 minutes while active. Include the instruction revision, last update, running, queued, finished, failed and blocked jobs by study, latest progress, missing uploads, next action and run links. Distinguish planned jobs from scheduler-confirmed jobs. Stream metrics during training where possible.
- **Findings.** Put a concise dated observation, evidence, diagnosis, fix, verification and next action in each run’s Notes. Link a longer `diagnosis.md` when useful. Include paired examples in a W&B Table for quick inspection. Compress older status entries into a short dated history and preserve the evidence.
- **Evaluations.** Upload complete `eval.jsonl.gz` files as versioned artifacts for every base, pilot and scheduled evaluation. Include run ID, seed, stage, checkpoint percentage, split, question ID, original problem, raw output, extracted answer or solver verdict, reference answer, correctness, token count, stop reason and truncation flag. Preserve original English and raw FOL for all 150 ProverQA questions per checkpoint. Keep pending faithfulness reviews explicit.
- **GRPO.** Separately upload compressed `rollouts-*.jsonl.gz` shards with run ID, step, question ID, group and sample IDs, prompt, raw response, extracted prediction, reward, advantage and token counts. Include zero-advantage groups. Keep rich labels out of answer-only training.
- **Backfill.** Attach files to existing run IDs with distinct paths per checkpoint. The [W&B public API](https://docs.coreweave.com/products/wandb/ref/python/public-api/run) supports `run.upload_file()` and `run.notes` followed by `run.update()`. Start with the paired math outputs and the 6,000 ProverQA translations (8 runs × 5 checkpoints × 150 questions). If evaluations are missing, regenerate them from retained checkpoints where possible and label them as regenerated. Report missing originals or unavailable rollouts. Verify downloads, row counts and scores against the logged metrics. Link the files from the status report.

## ProverQA scope

**Scope** — Use ProverQA alone for the current autoformalization study. With 32 gold translations, the [single-seed SFT pilot](verifier_lab/paper/faithfulness/FIXED_SFT.md#final-checkpoint-results) already reached 149/150 correct verdicts on ProofWriter and 145/150 on ProntoQA. That leaves little room to measure how many verdicts can substitute for additional gold translations. Keep both datasets in the archive and leave the question of how to distribute verdicts across contexts for separate work.

**For collaborators** — Read the [agent instructions](AGENTS.md) and follow the plan for your assigned experiment. The [four-seed JSON](verifier_lab/supervision/four_seed_plan.json) applies only to ProverQA. The repository launcher reproduces the original 39 ProverQA endpoints. Keep the archive intact and continue the active study in its separate work directory.

## Four-seed experiment

Use `fixed-c-r-v2` as the protocol name. Retain the [original model, data and training settings](#setup-for-replication) except for the changes specified here. The unit of comparison is one completed two-stage trajectory.

**Use Qwen3 in non-thinking mode throughout.** Set `enable_thinking=False` for initial SFT, continued SFT, GRPO rollouts and every evaluation, including the base model. Use the same [prompt formatter](verifier_lab/supervision/train.py#L27) across all four seeds. Supervise only the FOL translation and EOS. Record `enable_thinking=false` in each run’s recipe and W&B config.

| Stage | Gold FOL examples | Additional distinct verdicts | Per seed | All four seeds |
|---|---|---|---:|---:|
| Initial SFT | 32, 64, 128, 256, 512 | 0 | 5 | 20 |
| Continued SFT | 32, 64, 128, 256, 512 | 0 | 5 | 20 |
| Verdict GRPO | 32, 64, 128, 256 | 32, 64, 128, 256, 512, 1,024, 2,048 | 28 | 112 |

1. Train one initial SFT model for each seed and gold count. Use **C = 3,315,859,551,944,704** estimated model FLOPs. Preserve the nested gold and verdict pools for each seed. Use the same [split generator](verifier_lab/supervision/substitution.py) for seed 521. Check `substitution.digest(substitution.design(seed))` against `design_sha256` in the plan.
2. Start every continuation independently from the matching final SFT adapter. Spend **R = 36,000,000,000,000,000** additional model FLOPs on either continued SFT on the same gold examples or GRPO on the specified verdict prefix. Cross every listed GRPO gold count with all seven verdict counts. Use fresh rollouts on repeated visits. Reward is binary solver verdict agreement. Never supply gold FOL during GRPO.
3. Every final model therefore gets **C + R**. Use the same [FLOP estimator](verifier_lab/supervision/flops.py) throughout. Target C within 0.1% and R within 1%. Scale passes inversely with pool size. Log actual compute, passes and optimizer updates. Set the continued SFT learning rate schedule for the full second stage before starting the batch.

### Evaluation and plots

- Evaluate at **20%, 40%, 60%, 80% and 100% of each stage’s compute**. Save the first completed batch crossing each intermediate threshold and the actual stage endpoint. Store the adapter, measured FLOPs and all 150 greedy development translations with solver predictions. Keep the 300 test questions held out.
- The fifth evaluation is also the start of stage two. Reuse it across all branches. Each trajectory has **ten evaluations** plus an optional shared 0% base model. With shared starts there are 20 initial SFT models and 132 final models, giving **760 distinct evaluations** and **114,000 translations** before the optional base.
- Produce `accuracy_128.png`, `accuracy_256.png`, `accuracy_512.png` and the corresponding `faithfulness_*.png` figures. For each reference size n, compare continued SFT on n gold labels with trajectories starting from m < n. Use separate SFT and continuation percentage axes. The reference continues through stage two. Show individual seeds and the four-seed mean ± sample SD. Label incomplete results and exclude them from four-seed means.
- Report final scores at matched compute. Show the best observed development scores and checkpoint locations separately as diagnostics. A simultaneous match requires both metrics at the same checkpoint. Keep unresolved faithfulness scores missing.

### Implementation and logging

The [machine-readable plan](verifier_lab/supervision/four_seed_plan.json) defines the grid and run names. Extend training, checkpoint evaluation, scoring, plotting and the [W&B exporter](verifier_lab/log_wandb.py) for v2. The v1 scripts restrict seeds and pool sizes, replay older evaluation intervals and treat the initial SFT model as the SFT endpoint. Verify the new grid on CPU before using a GPU. In particular, `s521.n512.sft` must feed `s521.n512.continued_sft`, and each smaller start must feed eight independent branches.

Use [hantao-research/rl_data](https://wandb.ai/hantao-research/rl_data) with a unique v2 group per batch. Link each continuation to its initial run and log stage progress, total FLOPs, training curves, verdict accuracy and reviewed faithfulness. Include the seed, gold count, verdict count, protocol and source commit. Return the W&B group, run links, plots and incomplete review counts. The [original logging example](#log-a-reproduction-to-wb) documents authentication and preview mode.

## What we are testing

How many additional verdict labels let a model trained with fewer gold first-order logic (FOL) translations match a larger supervised model? A match requires the same final model to reach the reference on **both** verdict accuracy and strict translation faithfulness. Compare verdict pool sizes at fixed gold count and fixed GRPO compute.

**Current finding.** With 64 gold translations and 1,024 verdicts, mean accuracy reached 77.3% versus 76.7% for 128 gold alone. Faithfulness was 46.7% versus 47.8%. With 128 gold and 2,048 verdicts, the gaps to 256 gold alone were −0.4 and −2.2 percentage points. None of the five repeated GRPO settings matched a larger repeated SFT baseline on both means. This is a descriptive result on development data. Three seeds and a partial grid do not establish a general exchange rate.

## Completed experiments from the original three-seed study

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

These settings describe the archived `fixed-c-r-v1` protocol. The four-seed study keeps the same student and data and extends the SFT-only controls by R. All experiment paths below are relative to [verifier_lab](verifier_lab/).

- Use `Qwen/Qwen3-1.7B` at revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, thinking disabled, a frozen BF16 backbone and FP32 LoRA with rank 16, alpha 32 and zero dropout.
- Use the [screened training release](verifier_lab/data/proverqa_release_v1/train/). Join prompts, formulas and verdicts by `id`. Of 6,050 candidates, 4,325 passed screening. Per seed, reserve 512 original questions for nested SFT subsets. Draw nested verdict pools from a separate shuffle of the remaining 3,813 questions. Preserve the order in `runs/substitution_fixed/s<seed>/design.json`.
- SFT masks prompt tokens and trains on gold premises, query and EOS. Each model spends about 3.316 × 10¹⁵ estimated model FLOPs. Each GRPO run starts independently at its matching SFT endpoint and adds 3.6 × 10¹⁶ FLOPs. SFT and SFT + GRPO therefore have different total compute.
- GRPO samples four translations per question at temperature 0.8, up to 768 tokens. Reward is 1 for a matching solver verdict and 0 otherwise. No gold FOL enters GRPO. The starting learning rates are 1.6 × 10⁻⁴ for SFT and 10⁻⁴ for GRPO. See the [training and evaluation instructions](verifier_lab/REPRODUCE.md) for schedules and exact commands.
- Generate one greedy translation per question on the same 150 development questions, 50 per difficulty. Reserve the 300 test questions. A strict pass requires all premises and the query to preserve their English meaning. Qualified, erroneous and invalid translations receive zero. AI review has no independent human validation. The joint metric counts questions where both the solver verdict and the translation pass.

## Log a reproduction to W&B

The following commands reproduce the **original study**. For the four-seed batch, follow [implementation and logging](#implementation-and-logging) above.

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

## Math experiments

**Sandy’s agent chooses the math training settings and step counts.** Run small pilots on the training split and evaluate on development questions. Choose learning rates, schedules, batch sizes, rollout group size, sampling settings and token limits. Check coverage of the largest pools, solution truncation, the fraction of GRPO groups with mixed rewards and whether development accuracy improves. Use those measurements to choose the two math budgets below. The numerical ProverQA budgets and step counts apply only to ProverQA.

Before the main runs, record the pilot evidence, chosen configs, FLOP targets, tolerances and expected steps in a versioned run manifest. Freeze the SFT and GRPO recipes across both experiments and all four seeds. Vary steps and passes as needed to meet the budgets. Do not tune individual configurations separately for each label count or use test scores for calibration. Start the main runs fresh from the pinned model.

### Shared data and supervision

Use the [expanded MATH training split](https://github.com/openai/prm800k#math-splits). Remove empty labels and duplicate questions, check for evaluation overlap and reserve a fixed development split. Keep [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) for final evaluation and AIME for transfer. Record dataset revisions and split IDs. Use seeds **73, 137, 293 and 521**. For each seed, shuffle within subject and difficulty to draw a representative ordered set of 512 problems and a separate ordered pool of 8,192 problems.

Use the [same Qwen3 student](#setup-for-replication) with `enable_thinking=False` throughout. Ask for a worked solution and a boxed final answer. SFT masks the prompt and learns the reference solution including its answer. GRPO sees only the problem. Give reward 1 if the extracted final answer is mathematically equivalent to the reference answer and 0 otherwise, including missing or unparseable answers. Validate and freeze the [grader](https://github.com/huggingface/Math-Verify) during pilots. Keep reference solutions out of GRPO prompts, rewards and updates.

### Experiment 1 — How much does revealing a solution help?

Keep the **same 512 problem IDs** across every row within a seed. Reveal worked solutions for the first m problems. Use only the answers for the remaining 512 − m.

| Worked solutions for SFT (m) | Answer-only problems for GRPO (x) |
|---:|---:|
| 512 | 0 |
| 256 | 256 |
| 128 | 384 |
| 64 | 448 |
| 32 | 480 |
| 0 | 512 |

### Experiment 2 — How many additional answers replace demonstrations?

Reuse the **512-solution continued SFT** reference and the initial SFT checkpoints from experiment 1. Cross **m = 32, 64, 128, 256** with **x = 128, 256, 512, 1,024, 2,048, 4,096, 8,192**. Take the first x questions from the separate pool, common across m. This gives 28 continuations per seed. The two experiments’ 256 + 256 runs use different questions. Keep their IDs distinct.

For each m, plot the paired accuracy gap to the reference against x. Report the smallest tested x whose four-seed mean reaches the reference at the fixed endpoint. Show per-seed gaps and variability. If none reaches it, report that explicitly. Across both experiments, check for **34 distinct endpoints per seed** (6 + 28), or **136 total**, excluding pilots and intermediate checkpoints.

### Fixed compute and evaluation

- **C is the initial SFT budget** on m demonstrations. **R is the GRPO budget** on x answers. Use the same C and the same R for every mixed run. Start each continuation independently from its matching SFT checkpoint. Revisit smaller pools more often, sampling fresh rollouts. Choose C and R large enough to cover all 512 demonstrations and all 8,192 answers in their respective largest runs and allow enough updates for learning in the pilots.
- **Pure controls** get the same total C + R. For 512 + 0, spend R continuing SFT on the same 512 problems after C. For 0 + 512, run GRPO from the base model for C + R and also save the point at R for a comparison at equal GRPO compute. Label both pure controls separately from the mixed runs.
- Measure estimated model FLOPs consistently, including rollout generation, policy scoring and training updates. Log actual FLOPs, passes, steps, tokens and effective updates. Account for evaluation and pilot costs separately.
- Evaluate greedy answer accuracy on development data at **20%, 40%, 60%, 80% and 100%** of each stage’s compute. Use C and R as the two intervals for the pure controls too. Save outputs and checkpoints. Report fixed endpoints on MATH-500 and AIME separately. Audit reasoning validity on a common blinded sample, allowing alternative correct solutions.
- Log to [hantao-research/rl_data](https://wandb.ai/hantao-research/rl_data) in a separate math group. Include the source commit, manifest, seed, m, x, parent checkpoint and actual compute. Use run IDs such as `math.e1.s73.m256.x256` and `math.e2.s73.m256.x256`. Return the group, run links, curves, endpoint table and any budget deviations.

## Maintaining this file

Timestamp each new instruction in UTC and keep the active assignment at the top of `main`. Summarize superseded instructions as needed. Preserve decisions, run IDs, seeds, data sizes, budgets and requested checkpoints. For completed batches, record the W&B group, source commit, scores and remaining review work. Keep the live status in W&B and distinguish historical results from new runs.
