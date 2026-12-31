# Autoformalization and post-training

## How much gold FOL can verdict supervision replace?

**[Current project state and experiment handoff](project_state.md)** · [Four-seed experiment](project_state.md#four-seed-experiment) · [W&B logging for collaborators](project_state.md#implementation-and-logging)

The [post-training study](verifier_lab/) varies the number of formal translations used for SFT and the number of additional verdicts used for GRPO on ProverQA. It fixes the compute budget for each stage. The snapshot contains the training code, screened data, per-run configurations, generated formulas, annotations, raw rollouts and reports.

- [Start here to reproduce the experiments](verifier_lab/REPRODUCE.md) · [Instructions for a coding agent](AGENTS.md)
- [Screened training data](verifier_lab/data/proverqa_release_v1/train/) · [Data provenance](verifier_lab/supervision/PROVERQA_EXPANDED.md) · [Original and cleaned datasets](verifier_lab/data/)
- [All 39 endpoints](verifier_lab/runs/substitution_fixed/PROGRESS.md) · [Summary CSV](verifier_lab/runs/substitution_fixed/summary.csv) · [Intermediate accuracy](verifier_lab/runs/substitution_fixed/ACCURACY.md) · [Faithfulness rubric](verifier_lab/paper/curves/faithfulness_512.md)
- Seed 73 figures · [512-gold verdict accuracy](verifier_lab/runs/substitution_fixed/accuracy_512.png) · [512-gold faithfulness](verifier_lab/runs/substitution_fixed/faithfulness_512.png) · [All baseline comparisons](verifier_lab/runs/substitution_fixed/catchup.png)

## Original OPSD autoformalization project

The earlier context distillation and on-policy context distillation study uses ProverQA, ProofWriter and ProntoQA. Its pipeline translates English into FOL and uses Vampire for verdicts.

- [Source, training, evaluation and figures](opsd_autoformal/)
- [Additional instance scripts](opsd_autoformal/contrib_inst2_inst3/)
- The `opsd_autoformal/INSTRUCT_*.md` files describe the original instance setup.
- [Final talk deck](Hantao_EOI.pptx)

The earlier OPSD project kept its external artifacts on S3. The post-training data and records in `verifier_lab/` are included in this repository. Model weights and optimizer states are excluded.
