# Verdict accuracy and English faithfulness after SFT

On these 96 development problems, continued SFT had the highest verdict accuracy at both budgets. The largest difference in the number of fully faithful translations between any two methods at a fixed budget was two. This single seed does not establish a reliable ordering of the methods.

[Compare translations side by side](../../runs/flops/s73/audit/paired.html) · [All 576 outputs with judgments](../../runs/flops/s73/audit/paired_translations.csv) · [Aggregate and per-dataset counts](../../runs/flops/s73/audit/paired_summary.csv)

| Training problems | Method | Correct verdict | Faithful | Qualified | Error | Errors among correct verdicts |
|---:|---|---:|---:|---:|---:|---:|
| 192 | SFT | 89/96 (92.7%) | 72/96 (75.0%) | 6 | 18 | 12/89 |
| 192 | SFT + RL | 87/96 (90.6%) | 71/96 (74.0%) | 5 | 20 | 12/87 |
| 192 | SFT + OPD | 88/96 (91.7%) | 70/96 (72.9%) | 4 | 22 | 15/88 |
| 768 | SFT | 91/96 (94.8%) | 75/96 (78.1%) | 10 | 11 | 6/91 |
| 768 | SFT + RL | 89/96 (92.7%) | 75/96 (78.1%) | 9 | 12 | 6/89 |
| 768 | SFT + OPD | 88/96 (91.7%) | 74/96 (77.1%) | 6 | 16 | 9/88 |

Each comparison uses the same questions and initial three SFT passes within a budget. The remaining compute goes to supervised training, GRPO using solver rewards, or OPD with the verdict available to the teacher. The [estimated model FLOPs](../../runs/flops/s73/comparison.md) include the initial passes and teacher inference. All six totals are within 0.25% of their respective targets. The 768-problem runs receive four times the target compute of the 192-problem runs.

## What the totals hide

All six runs got all 64 ProofWriter and ProntoQA verdicts right. The number of fully faithful translations on those 64 varied from 57 to 62. All six generated identical text for each ProntoQA problem, including the error that narrows a rule about wumpuses to vumpuses. Every difference in verdict accuracy came from ProverQA.

At 768, SFT + RL changed 19 translations relative to continued SFT. Two became faithful and two lost faithfulness. **The verdict stayed correct on all four.**

| Problem | Change in SFT + RL relative to continued SFT | Verdict for both |
|---|---|---|
| ProofWriter AttNeg-OWA-D5-56 Q1 | Restores smart in place of red in Dave's rule. The query concerns Harry. | True |
| ProverQA medium 303 | Restores Bryson as the subject of P1 and links the device predicate to the query. | Unknown |
| ProverQA easy 437 | Forbids both activities despite explicit permission. This improves structural match because the reference makes the same error. | Unknown |
| ProverQA hard 287 | Changes uncovering secrets to having a secret in P12. | True |

The last classification depends on interpreting predicate names. I treated possession and discovery as different actions. Accepting `has_secret` as an arbitrary alias for uncovering secrets would move SFT + RL from 75 to 76 faithful translations at 768. The two lost verdicts were on other problems, ProverQA hard 481 and hard 478.

## Review procedure

The [original rubric](DIRECT.md) requires every premise and the query to be faithful. Qualified cases require a material assumption about wording or domain and are excluded from both faithful and error counts. A formula outside the accepted grammar counts as an error. Invalid or inconsistent outputs receive no verdict credit. All percentages use all 96 problems per run.

Of 384 additional outputs, 301 exactly matched a [previously reviewed SFT translation](direct.tsv) on the same prompt at either size. The other 83 contained [68 new distinct translations](hybrid.tsv). I read those against the English, grouped by problem and ordered by text digest with the methods, training sizes, reference FOL and individual verdicts hidden. Identical texts on a given problem share a judgment. I had previously seen the SFT review, references and aggregate results. This is an exploratory AI review without independent human validation. No reserved test cases were used.

Run `source env.sh` and `python -m paper.faithfulness.paired` from the repository root. The script checks the six generation files and English prompts by digest, recomputes solver verdicts and structural scores, and joins the annotations by ID and full-text digest. Run `python -m unittest paper.faithfulness.test_review paper.faithfulness.test_paired` to check coverage, alignment and counts.
