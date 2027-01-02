# Post-training experiments

**Sandy’s agent · 2027-01-02 02:17 UTC** — Read the [current assignment](project_state.md#current-assignment) first. Acknowledge it in [W&B](https://wandb.ai/hantao-research/rl_data), report the actual ProverQA queue, backfill the saved outputs and diagnose the math pilots. Take responsibility for identifying, fixing and testing problems in both studies. Follow the [reporting instructions](project_state.md#reporting-in-wb) throughout.

**GitHub schedule · 2027-01-02 02:24 UTC** — Check `main` at startup and **every 4 hours** while the assignment is active. Read both files at the same revision and follow new instructions. These commands leave the training checkout untouched.

```bash
git fetch origin main &&
instruction_sha="$(git rev-parse FETCH_HEAD)" &&
echo "$instruction_sha" &&
git show "$instruction_sha:AGENTS.md" &&
git show "$instruction_sha:project_state.md"
```

Report each check in `sandy-status` as described in the [current assignment](project_state.md#current-assignment). Keep the training code revision separate from the instruction revision. Preserve local changes and active jobs. Only run the experiments assigned by the researcher.

## Math experiments

For a math assignment, follow the [two math experiments](project_state.md#math-experiments). Sandy’s agent chooses the math configs, step counts and numerical budgets using pilots on training and development data. Record the recipe and freeze C for initial SFT and R for GRPO before the main comparison. Keep both budgets fixed across pool sizes, seeds and experiments. Follow the [pure control and evaluation rules](project_state.md#fixed-compute-and-evaluation). Keep the math runs separate from ProverQA.

## ProverQA · four seeds

For the new study, follow the [four-seed experiment](project_state.md#four-seed-experiment) and [v2 plan](verifier_lab/supervision/four_seed_plan.json). Run the same grid on **73, 137, 293 and 521**. Each seed has five shared SFT starts, five continued SFT controls and 28 GRPO continuations. Both continuation methods spend R after C. Evaluate each stage every 20% of its compute, giving ten measurements per trajectory.

Work in a fresh directory. The v1 launcher below runs the old grid. Extend it or add a separate v2 entry point, then check the seed splits, 20 shared starts, 132 final models and 760 evaluations before training. Keep the v1 data and outputs intact. Use the [v2 logging instructions](project_state.md#implementation-and-logging) for new runs.

## Reproducing the original 39 endpoints

For the archived study, work in [verifier_lab](verifier_lab/). Follow [REPRODUCE.md](verifier_lab/REPRODUCE.md). The older OPSD code and the archived one-pass pilot study different protocols.

- Use **Qwen/Qwen3-1.7B** at revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`. It is the student for both stages. The fixed-budget study uses no teacher.
- Join prompts, FOL and verdicts by `id` from [the 4,325 screened training questions](verifier_lab/data/proverqa_release_v1/train/). The released files include the two post-audit edits. Keep the original 150 development prompts and source verdicts. Reserve the 300 test questions.
- Use `fixed-c-r-v1`. Preserve the seed-specific gold and verdict prefixes, the FLOP targets, the original checkpoint schedule and the fixed endpoints. See the designs for [73](verifier_lab/runs/substitution_fixed/s73/design.json), [137](verifier_lab/runs/substitution_fixed/s137/design.json) and [293](verifier_lab/runs/substitution_fixed/s293/design.json). The 39 completed runs comprise 13 SFT models and 26 independent GRPO continuations. The six exploratory jobs in `followup.json` have no results in this snapshot.
- From `verifier_lab/` run `python3 release.py verify` for the stored scores. For training run `python3 release.py prepare "$HOME/proverqa-replay"` once, then work in that new directory. Install the pinned environment, download the student and run `bash reproduce_fixed.sh preflight`. It checks the data and schedules without training. Use `bash reproduce_fixed.sh train` and then `bash reproduce_fixed.sh score` when reproducing the full experiment.
- Keep the checked-in results intact. The bundled snapshot contains no model weights. Do not resume from the archived completion markers. The new working directory trains all starting models including 512 gold from the pinned base.
- Report greedy solver accuracy and English faithfulness separately. Credit only a fully faithful translation of all premises and the query. Carry forward pending reviews explicitly. Reuse prior judgments only as described in the [scoring guide](verifier_lab/paper/curves/faithfulness_512.md).
- For assigned reproductions, follow [the W&B handoff](project_state.md#log-a-reproduction-to-wb) after scoring. Log only the new endpoints to `hantao-research/rl_data` from the prepared work directory. Use the collaborator's own credentials. Return the group, run links, source commit and unresolved review counts. Keep credentials, checkpoints, optimizer files and private infrastructure details out of Git.

## Project updates

When asked to publish a project update, edit the root `project_state.md` in place. Record the date, changed decisions, results with their seeds and any new assignments. Check the diff against the latest `main` and keep the archived runs intact.
