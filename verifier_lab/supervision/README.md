# How should we use verdicts and formalizations in post-training?

When the only label is a verdict, how can we turn it into useful supervision for generating formulas? When we also have the correct formulas, does reusing those same questions for verification improve on further supervised training?

The [fixed SFT and GRPO compute study](SUBSTITUTION_FIXED.md) compares 32 through 512 gold translations and up to 2,048 independent verdict labels on ProverQA. Every SFT start uses the same budget C. Every GRPO continuation adds the same budget R. See the [findings](../paper/faithfulness/SUBSTITUTION_FIXED.md), [accuracy curves](../runs/substitution_fixed/ACCURACY.md), [development scores](../runs/substitution_fixed/PROGRESS.md), [figure](../runs/substitution_fixed/curves.png), [compute audit](../runs/substitution_fixed/training.csv) and [English and FOL reader](../runs/substitution_fixed/review.html).

The [fresh-verdict study](../paper/faithfulness/VERDICT_CURVE.md) holds the 32- and 64-question SFT checkpoints fixed and compares increasing numbers of new verdicts with 128-question SFT. See the [expanded ProverQA data audit](PROVERQA_EXPANDED.md), [live score table](../runs/verdict_curve/s73/PROGRESS.md) and [closely related work](../paper/VERDICT_LITERATURE.md).

The [ProverQA learning curves](../paper/faithfulness/PROVER_CURVE.md) compare eight saved checkpoints per training size on 150 development questions. Verdict accuracy peaked at 47% of steps in each run. Strict faithfulness peaked at different points. See the [step plot](../runs/prover_curve/s73/curves.png), [compute plot](../runs/prover_curve/s73/curves_flops.png) and [side-by-side examples](../runs/prover_curve/s73/review.html).

The [fixed-compute SFT comparison](../paper/faithfulness/FIXED_SFT.md) uses 3.2 × 10¹⁵ estimated FLOPs per model. Within each dataset the 32-, 64- and 128-example models take optimizer steps in a 4:2:1 ratio using smaller batches for the smaller pools. At 32 and 128 examples, strict faithfulness was 54 and 58 out of 150 on ProverQA, 145 and 146 on ProofWriter, and 141 and 146 on ProntoQA. See the [figure](../runs/fixed_sft/s73/scaling.png), [steps and budgets](../runs/fixed_sft/s73/training.csv) and [reader](../runs/fixed_sft/s73/review.html).

The [earlier SFT study](../paper/faithfulness/SOLO.md) increases total compute with label count for the same nested sets of 32, 64 and 128 gold translations. The [figure](../runs/solo_sft/s73/scaling.png) and [reader](../runs/solo_sft/s73/review.html) show both verdicts and full translations.

The [verdict and gold-FOL reward comparison](../paper/faithfulness/VERDICT.md) uses the same six SFT checkpoints and GRPO rate of 1e-4. The [plot](../runs/clean192/s73/sweep/verdict_1e-4/rewards.png) and [translation reader](../runs/clean192/s73/sweep/verdict_1e-4/review.html) show where the rewards differ. After one epoch, the gold-FOL reward led by ten faithful translations on 96 development questions. Two SFT epochs alone beat both one-epoch continuations.

The [compute allocation study](../paper/faithfulness/SWEEP.md) varies the switch from SFT to binary GRPO over six checkpoints on one SFT trajectory. It holds the 192 training questions and the target of 4.8 × 10¹⁵ estimated model FLOPs fixed. The [results table](../runs/clean192/s73/sweep/summary.csv) reports realized costs and the [translation reader](../runs/clean192/s73/sweep/review.html) compares all 13 checkpoints.

The [GRPO learning rate comparison](../paper/faithfulness/LR_SWEEP.md) restarts from one epoch of SFT at four rates. The [question reader](../runs/clean192/s73/sweep/e1/learning_rates/review.html) compares the translations and the [development scores](../runs/clean192/s73/sweep/e1/learning_rates/summary.csv) include compute, correct verdicts, faithfulness and Z3 equivalence.

The [one-epoch GRPO diagnostic](../paper/faithfulness/GRPO_DIAGNOSIS.md) checks how much the policy learned on training questions and whether the improvement transferred to development questions. See the [paired estimates and loss curves](../runs/clean192/s73/sweep/e1/diagnosis/diagnosis.png).

The [192-question comparison with consistent names](../paper/faithfulness/CLEAN.md) uses the [cleaned datasets](../data/autoformalization-clean-names.zip) and a [reversible naming policy](CLEAN.md). Continued SFT and SFT + GRPO start from the same three-epoch SFT checkpoint and use the same 192 formalizations for training. Both reached 88/96 correct verdicts and 72/96 faithful translations on development data. The [checkpoint audit](../paper/faithfulness/VERIFY_CLEAN.md) evaluates the final adapters as they operated during training and measures the effect of merging them into BF16 weights. The [earlier gold FOL comparison](../paper/faithfulness/BINARY.md) used the original predicate names. Both studies use binary Z3 equivalence for GRPO. The five-method comparisons below use a different GRPO reward based on the source verdict.

See the [learning curves](../paper/curves/README.md) for a checkpoint analysis of continued SFT, GRPO and on-policy distillation after the same three-epoch start.

## The supervision bank

Each question has a prompt, reference premises and query, and a source verdict. A reference includes enough information to derive a verdict with the dataset's solver. **Count the reference once.** A separate verdict costs an additional label only for a question whose reference was withheld. Do not treat the two fields on one question as two independent annotations.

| Source and scope | Train | Dev | Test | Total questions | Distinct contexts |
|---|---:|---:|---:|---:|---:|
| [ProverQA](https://huggingface.co/datasets/opendatalab/ProverQA), original paper's easy, medium and hard problems | 1,050 | 150 | 300 | 1,500 | 1,500 |
| [ProofWriter](https://huggingface.co/datasets/hitachi-nlp/proofwriter_processed_OWA), depth 5, open world | 36,902 | 10,190 | 20,030 | 67,122 | 3,190 |
| [ProntoQA](https://huggingface.co/datasets/extraordinarylab/pronto-qa), binary | 9,000 | 200 | 800 | 10,000 | 10,000 |
| **Total** | **46,952** | **10,540** | **21,130** | **78,622** | **14,690** |

### How much independent data is there?

The unit of sampling is a context, also called a world. All questions about it share the same premises. ProverQA and ProntoQA have one question per context. A ProofWriter context has 12–24 questions, averaging 21.04. For example, one training context asks whether Dave is furry and whether Dave is not furry. Both use the same theory. Across the three ProofWriter splits, 12,281 pairs ask a statement and its explicit negation.

| Unique contexts | Train | Dev | Test | All |
|---|---:|---:|---:|---:|
| ProverQA | 1,050 | 150 | 300 | 1,500 |
| ProofWriter | 1,760 | 482 | 948 | 3,190 |
| ProntoQA | 9,000 | 200 | 800 | 10,000 |
| **Total** | **11,810** | **832** | **2,048** | **14,690** |

The main comparison samples one question per context before reading labels. This gives 1,760 possible ProofWriter training examples, with no extra examples reserved for warm-up. Each method gets equal counts per dataset at each budget. The remaining questions stay in the archive for possible follow-up evaluation. Exclude the original query and its negation from follow-up tests. Average within a context before averaging across contexts. The manifest records the distribution of question counts per context for each split.

The build checks for duplicate context text and exact premise multisets within each dataset, including across splits. Templated similarity may remain. ProverQA uses the 1,500 reference-annotated problems in the source dev directory, the paper's stratified seed-0 test split, and 50 further dev examples per difficulty held out from the remaining 1,200. The separate ProverGen-5000 file is outside this study. ProofWriter and ProntoQA retain the source splits.

The archive mirrors `data/supervision/<dataset>/<split>/`. Join files by `id`. Bare numeric IDs can repeat across difficulties and splits. The prompt file has `context`, `statement`, and `world`. The FOL file contains an ordered `premises` array and `conclusion`. Render one premise per line followed by a final line starting with ⊢. The verdict file contains `True`, `False`, or `Unknown`. ProntoQA supplies only the first two. The audit file contains solver results and available difficulty metadata. Training reads only the permitted fields. Keep audit files out of model prompts.

### Label provenance and limits

- ProverQA uses the source sentence-to-FOL maps in context order, including repeated premises. 15 source references disagreed with the supplied verdict. We inspected the text and repaired the formulas, preserving the source verdict. These edits were informed by the disagreement. They include 11 train, 1 dev and 3 test cases. See `proverqa_repairs.jsonl`. Exclude these cases in a sensitivity analysis.
- A second pass normalized co-occurring predicate aliases in 156 ProverQA problems. The allowlist includes inflections and spelling variants. Each normalization kept the solver verdict unchanged. One problem also had a repair, giving 170 distinct edited problems. See `proverqa_normalizations.jsonl` and `proverqa_aliases.tsv`. Ambiguities can remain.
- ProofWriter uses its structured facts and rules, with explicit positive and negative literals and forward derivation under open-world semantics. Equivalently, use distinct positive and negative predicates in a Horn program and test the signed query and its opposite separately. Reading the printed negation and arrows as unrestricted classical logic disagrees on 1,588 depth-5 questions, including 200 with inconsistent classical premises. See `classical_mismatches.jsonl`. Keep this distinction when comparing with older work.
- ProntoQA uses a deterministic grammar over the source sentences. The translator preserves negated statements. ProntoQA and ProverQA use classical entailment on the supported universal, function-free fragment.
- Every reference yields the source answer under the native solver. A second parser and a separate Z3 implementation checked all 78,622. This establishes **verdict consistency**. Human validation of all premise meanings remains outstanding. Treat the references as operational gold. The test sets overlap earlier studies, so disclose reuse in any paper.

## Two supervision settings

We measure what can be learned from a fixed collection of problems, then ask how the answer changes as we add problems. Hold the available inputs fixed within each comparison. Keep the two settings separate even if both annotations exist in the research archive.

The initial checkpoint is the unadapted Qwen3-1.7B. All runs see the same task instructions, including a blank syntax template whose literal text fails the parser. There are no paired demonstrations. The student receives a context and a query at inference. A frozen Qwen3-4B is available only in the distillation comparisons. Count its computation separately.

### Five methods at fixed data and estimated model FLOPs

The question with gold formalizations is **how should we spend the remaining training budget after a common SFT start?** All three methods first train the same Qwen3-1.7B for three passes on the same gold formulas. We save this checkpoint once and charge its full cost to each branch. Each branch merges that adapter, initializes a fresh adapter and optimizer in the same way, then spends its remaining compute on the same training problems.

| Method | Starting checkpoint | Use of remaining compute | Labels across all stages |
|---|---|---|---|
| SFT | Shared SFT checkpoint | Continue supervised updates on reference formulas | FOL |
| SFT + RL | Shared SFT checkpoint | GRPO with solver rewards | FOL and verdicts |
| SFT + OPD | Shared SFT checkpoint | OPD with verdict shown to teacher | FOL and verdicts |
| RL | Original Qwen3-1.7B | Spend full budget on GRPO with solver rewards | Verdicts |
| OPD | Original Qwen3-1.7B | Spend full budget on OPD with verdict shown to teacher | Verdicts |

Compare SFT + RL and SFT + OPD to **continued SFT**. The initial checkpoint is a diagnostic for learning progress. In the verdict-only setting, compare OPD to RL starting from the original student. Both have zero gold training examples. Access to a larger frozen teacher is part of the OPD recipe. The teacher's inference cost is included in the FLOP budget. These comparisons estimate the performance of each complete recipe on this system.

### Budgets and measurement

The primary comparison matches unique training problems and estimated model FLOPs within each dataset size. The 768-problem set includes all 192 earlier IDs. Each budget starts from the original student and permits no outside warm-up examples. We chose 25 trillion FLOPs per problem using the pilot workload to allow a complete first pass after SFT. The two sizes increase both the label count and the compute budget, so the difference across sizes cannot isolate the effect of more labels.

| Total problems | Per dataset | Target per method in 10¹⁵ FLOPs | Accepted total in 10¹⁵ FLOPs |
|---:|---:|---:|---:|
| 192 | 64 | 4.80 | 4.56–5.04 |
| 768 | 256 | 19.20 | 18.24–20.16 |

We follow [Shen et al., Appendix D](https://arxiv.org/pdf/2607.16097#page=19) in summing estimated model FLOPs by stage, with two operations per multiply-add. Their dense approximation uses 2NT for a forward pass and 6NT for full training. We adapt this calculation to the actual LoRA and rollout code. Our estimator is `qwen3-linear-lora16-v1` in `supervision/flops.py`.

Let B be the number of frozen attention and MLP projection weights, A the trainable LoRA weights, H the output projection weights, T the unpadded transformer positions and R the positions producing response logits. For each sequence, T equals prompt length plus response length minus one. The student uses a KV cache for generation and keeps only response logits when rescoring. The teacher has its own prompt length. The output layer shares weights with the embedding table and we count its matrix multiplication once.

| Model | B | A | H |
|---|---:|---:|---:|
| Student | 1,409,286,144 | 17,432,576 | 311,164,928 |
| Frozen teacher | 3,633,315,840 | 0 | 388,956,160 |

- A forward pass costs approximately `2(B + A)T + 2HR`. One student training pass costs `(4B + 6A)T + 4HR`. Frozen matrices need a forward pass and propagation of gradients to their inputs. Trainable adapter factors additionally require weight gradients. We check the parameter counts at model load.
- **SFT** pays for one training pass per batch, including the prompt positions. The common three-pass checkpoint costs 2.130 × 10¹⁵ FLOPs for 192 problems. All three FOL methods pay that amount, leaving 2.670 × 10¹⁵ for each continuation. At 768 problems, counting the tokenized training examples gives 8.754 × 10¹⁵ for initial SFT and 10.446 × 10¹⁵ for each continuation. The runner recomputes the charge from the actual logs.
- **GRPO** pays one student forward pass for every rollout, counting a prompt once per draw. Only groups with mixed rewards incur one old-policy forward pass and two student training passes. We log their own sequence lengths. No separate reference model is used.
- **OPD** pays for a student rollout, a frozen teacher forward pass on the verdict-conditioned prompt and the same student response, and a student training pass. Only the teacher receives the verdict.
- These estimates cover the dominant linear layers. They omit padding overhead, attention score products, elementwise operations, the optimizer, model loading, CPU verification and evaluation. We report elapsed training hours on one dedicated GPU separately, including model loading, verification and optimization, excluding queueing, final checkpoint writes and evaluation.
- Every stage covers all assigned questions before it may stop. Reuse only these questions in seeded permutations. Each batch has equal dataset counts. Near the target, round remaining visits to the nearest multiple of three using the mean cost per visit. Count all work including the last batch. Recompute the total and verify the learning rate and stopping rule from the logs. Exclude results outside ±5% from paired comparisons. Use the final trained checkpoint without early stopping on development scores.

The previous 192-problem time pilot is a separate system-cost diagnostic. Its continued SFT and SFT + OPD runs took 481.2 and 487.5 seconds, yet their estimated model costs were 14.38 and 6.98 × 10¹⁵ FLOPs. The earlier GRPO logs lack exact mixed-group token counts, so their costs cannot be recovered with the same precision.

### Evaluation

Use one greedy translation of up to 768 tokens on the same 32 development questions per dataset. The primary metric is mean solver accuracy across datasets. Invalid and inconsistent outputs score zero, including for Unknown. Count paired wins and losses for each comparison above. Also report validity, per-class recall, balanced accuracy and ordered formula-tree match up to consistent renaming. The latter can accept some lexical mistakes and reject equivalent rewrites. The evaluation process joins held-out reference formulas after generation. Keep those references out of training, sample selection and tuning of verdict-only methods.

This development study uses seed 73. Before drawing final conclusions, replicate with additional seeds, freeze recipes and evaluate on the 300 fixed test questions per dataset in `test_ids.json`. Use paired differences and resample contexts within datasets. For claims about reusable theories, check additional ProofWriter queries in each test context while excluding the original query and its negation.

### Training details

All adapters use rank 16. Initial SFT uses six prompts per batch and a starting learning rate of 1.6e-4. Each budgeted stage uses up to 24 prompts per batch for all five methods to amortize decoding. Rates start at 6e-5 for further SFT, 5e-6 for GRPO and 2e-5 for OPD. They decrease linearly toward 20% of the initial value as a function of cumulative stage FLOPs. The shared SFT schedule uses training steps.

GRPO samples four translations per prompt. Each receives reward one if its solver verdict matches, zero otherwise. GRPO uses normalized within-prompt advantages, two updates per informative batch, ratio clipping at 0.8 and 1.2 and no reference KL. Uniform groups have zero advantage and still consume rollout time. OPD uses one translation per prompt and full-vocabulary forward KL from a frozen Qwen3-4B teacher on the student's prefixes. Only the teacher sees the verdict. Sampling and distillation temperature are 0.8.

The older 48- and 192-problem diagnostic used six prompts per batch and one GRPO or OPD pass. Its three-pass SFT score and two-stage scores had unequal training costs. Retain those results for calibration only.

### Earlier pilot and prompt calibration

The earlier pilot gave every run 48 gold examples before continuing on 48 additional prompts. It studies incremental supervision after SFT. On the 96 dev examples the starting model got 68 right, additional SFT got 70 and GRPO got 68. Only 20 of 48 GRPO questions had mixed rewards. This single seed is exploratory.

For calibration, the unadapted student produced four samples on each of 48 training problems. The original instructions produced zero executable samples out of 192. A separate copyable format example yielded 118 executable samples and 39 verdict matches. Of those 39, 32 contained an example name absent from the input, and 19 ended in the exact example query. The calibration reveals a shortcut. It measures no training gains. These two sets of sampled outputs are excluded from training. The blank template replaces both prompts. The first 48 training questions were used for calibration, so the development experiment is exploratory. See `supervision/calibration.json`.

## Local reproduction

On the VM, run in the verifier_lab root after sourcing `env.sh`. For a fresh archive extraction, install the dependencies in a Python environment and run from the extracted root. The included data support the audit and evaluation checks without fetching models or rebuilding labels. Dependencies and source versions are in `requirements.txt` and `revisions.json`. The audit uses the archived parser from hantaoyu-theory/amazon_internship at b075ab60ce263861a1c7e443494758f1e9e97b16. The data build and model files are already present on this VM.

```bash
python fetch_data.py
python -m supervision.labels
python -m supervision.audit
python -m supervision.benchmark
CUDA_VISIBLE_DEVICES='' python -m unittest supervision.test_study supervision.test_regimes supervision.test_compute supervision.test_flops -v
mkdir -p models
python fetch_model.py Qwen/Qwen3-1.7B
python fetch_model.py Qwen/Qwen3-4B
python -m supervision.compute run --unit flops --seed 73 --budgets 64 256
```

The local worker serializes GPU access with a lock and logs to `logs/flops.log`. See `runs/flops/s73/comparison.md` for the current table, `summary.json` for costs and metrics, and `paired_differences.json` for the contrasts. Rebuild the report with `python -m supervision.compute report --unit flops`. The worker validates nested IDs, per-batch training IDs, checkpoint hashes, cumulative costs and shared dev IDs. A completed run writes `finished.json`, including any runs outside the target window. The older elapsed-time report stays under `runs/compute/s73/` and can be reproduced with `--unit seconds --budgets 64`. The old fixed-pass report stays under `runs/regimes/schema/s73/`.

The earlier frozen rollout pool is separate from these runs. Use `python -m supervision.pilot` only to reproduce the old warm-start comparison. Reproduce the two prompt diagnostics using `python -m supervision.coverage --n 16` and `python -m supervision.coverage --layout --n 16`, followed by `python -m supervision.calibration` with that old pilot in place.
