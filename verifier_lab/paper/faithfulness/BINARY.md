# Gold FOL as an SFT target or a binary GRPO reward

[Per-dataset results](../../runs/binary_grpo/s73/n64/summary.csv) · [All translations and reviews](../../runs/binary_grpo/s73/n64/translations.csv) · [Paired comparisons](../../runs/binary_grpo/s73/n64/comparison.json) · [Budget audit](../../runs/binary_grpo/s73/n64/audit.json)

**The two matched continuations got the same 89 verdicts right.** GRPO gained two faithful translations and lost three relative to continued SFT. The net difference of one translation on this single seed gives little evidence for ranking the methods.

| Checkpoint | Total FLOPs (10¹⁵) | Correct verdict | Faithful | Qualified | Error | Passed Z3 |
|---|---:|---:|---:|---:|---:|---:|
| Initial SFT, 3 epochs | 2.130 | 88/96 (91.7%) | 72/96 (75.0%) | 6 | 18 | 59/96 |
| Continued SFT | 4.802 | 89/96 (92.7%) | 72/96 (75.0%) | 6 | 18 | 59/96 |
| Initial SFT + GRPO | 4.800 | 89/96 (92.7%) | 71/96 (74.0%) | 6 | 19 | 58/96 |

The continuations differed by 0.044% in estimated model FLOPs. Continued SFT used 31 additional optimizer steps over 3.77 more passes. GRPO used 12 rollout batches, 22 optimizer steps and 1.33 passes. The initial checkpoint shows the common starting performance.

| Dataset | Continued SFT verdict | GRPO verdict | Continued SFT faithful | GRPO faithful | Continued SFT Z3 | GRPO Z3 |
|---|---:|---:|---:|---:|---:|---:|
| ProverQA | 25/32 | 25/32 | 13/32 | 13/32 | 0/32 | 0/32 |
| ProofWriter | 32/32 | 32/32 | 28/32 | 27/32 | 28/32 | 27/32 |
| ProntoQA | 32/32 | 32/32 | 31/32 | 31/32 | 31/32 | 31/32 |

The continuations generated different text on 24 of 96 inputs. All five changes in strict English faithfulness were on ProofWriter. GRPO corrected two reversals of who chases whom. It introduced another reversal, omitted a rule, and collapsed “kind” and “nice” into one predicate. Both models still got all five questions right. Across all three datasets, 12 of 89 correct verdicts for continued SFT and 14 of 89 for GRPO had definite translation errors.

**The main limitation is clearest on ProverQA.** Both continuations passed zero strict Z3 checks there despite 13 faithful translations each. A comparison using this reward is sensitive to agreement with the reference vocabulary. It leaves open how well GRPO would use the underlying logic if valid naming variants were accepted.

## What each model saw

Both continuations start from the same saved three-epoch Qwen3-1.7B adapter. The seed is 73. Each training set contains exactly 192 gold formalizations, one per independent context, split evenly across ProverQA, ProofWriter depth 5 and ProntoQA. The model sees only the English and the existing schema instructions at generation time. Neither continuation requires any training verdicts, a teacher or extra questions. The 96 development prompts are the same for all three checkpoints. The 900 reserved test questions remain unevaluated.

- Continued SFT spends the remaining model FLOPs on supervised tokens in the reference completion. The prompt is masked. This is the archived baseline.
- GRPO samples four candidates per prompt at temperature 0.8 and gives each a single binary score against the reference. Within-prompt normalization, ratio clipping at 0.8 and 1.2, two optimizer steps per informative batch, no reference KL, and an initial learning rate of 0.000005 follow the existing [training protocol](../../supervision/README.md). Every GRPO batch has a saved adapter. The final checkpoint is used without selection on development scores.

Each method pays the original 2.130 × 10¹⁵ estimated model FLOPs for the common start. The target is 4.8 × 10¹⁵ total per method, with a ±5% tolerance. Model FLOPs include sampling, old-policy scoring and training. CPU verification, evaluation and file I/O are outside this compute estimate.

## Binary reward

The [checker](../../supervision/binary_reward.py) parses the expected ordered premises and a separate query. It asks Z3 whether there exists an interpretation in which any paired formulas differ. For references G and student outputs S, indexed over premises and query, the check is

$$
R(S,G) = \mathbf{1}\!\left[\operatorname{UNSAT}\!\left(\bigvee_i (G_i \oplus S_i)\right)\right].
$$

The query is checked on its own. Other premises cannot mask a mistranslation. A malformed response, wrong number of formulas or counterexample earns zero. An inconclusive solver result stops the run. ProverQA and ProntoQA use classical semantics. ProofWriter uses distinct positive and negative predicates in signed Horn rules, preserving forward inference with explicit negatives. Bound variables may be renamed. Predicate and constant names are fixed. This measures ordered logical equivalence under a shared vocabulary.

In the [offline check](../../runs/binary_grpo/s73/n64/preflight.json), all 192 references earned one against themselves. Of 924 archived rollouts from a previous model run, 710 passed, 203 had a counterexample, seven were malformed and four had a different number of formulas. Thirty of 231 groups contained both scores. These rollouts were used only to check the verifier.

## What drove GRPO updates?

The new continuation visited all 192 questions and revisited 63, generating 1,020 translations in 255 groups of four. A replay reproduced every binary training score. Of 794 accepted translations, **793 were identical to the gold text**. The one exception, ProverQA medium 332, changed the grouping of an OR expression. Z3 accepted the associative rewrite. Of the remaining 226 rollouts, 214 had a counterexample, ten were malformed and two had a different number of formulas.

| Dataset | Passes / samples | Groups with both rewards | Mixed groups differing only in predicate names |
|---|---:|---:|---:|
| ProverQA | 122 / 340 | 21 / 85 | 13 |
| ProofWriter | 332 / 340 | 8 / 85 | 3 |
| ProntoQA | 340 / 340 | 0 / 85 | 0 |
| All | 794 / 1,020 | 29 / 255 | 16 |

Only 29 groups had nonzero advantages. In **16 of those 29 groups** all passing strings were exact copies of the reference and all failing strings differed from it only by a one-to-one change of predicate names. The [diagnostic](../../runs/binary_grpo/s73/n64/diagnostics.json) requires identical arguments, constants, binders and connective trees. This includes simple inflections and some changes that could affect meaning. The count measures how often naming determines the reward within a group. It does not establish that every rejected variant is faithful, or measure the size of its gradient.

## What the vocabulary assumption costs

ProverQA easy 157 illustrates two distinct naming issues. The [source](../../data/pq/easy.json#L3026) and [reference](../../data/supervision/proverqa/dev/fol.jsonl#L17) use `appreciates_tradition(Maximiliano)`. The [continued SFT output](../../runs/flops/s73/n64/sft/dev.jsonl#L1) uses `appreciate_tradition(Maximiliano)`. The source FOL files contain three occurrences of the former and zero of the latter. Neither exact predicate occurs in the 192 training references.

Across the 64 selected ProverQA training questions, six predicates start with `appreciate_` and three with `appreciates_`, accounting for 17 and eight occurrences respectively. The references contain 14 pairs that differ only by adding an s to the first word, including `conduct_experiments` and `conducts_experiments`. In these cleaned labels each pair appears in separate contexts. Within a single context, preprocessing had already normalized co-occurring aliases in six of the 64 questions. One [example](../../data/supervision/proverqa_normalizations.jsonl#L4) uses both `have_experience` and `has_experience`. The [vocabulary audit](../../runs/binary_grpo/s73/n64/vocabulary.json) records the counts and IDs.

The exact spelling convention can penalize a faithful translation. Other differences matter too. In ProverQA easy 297, an output conjoins two premises while preserving their meaning. In easy 437, the English explicitly permits both activities, while the reference uses exclusive OR. A formal check against that reference rejects the student's inclusive OR.

## Evaluation and reproduction

Verdict accuracy is computed by executing the student translation and comparing the result with the held-out verdict. Every invalid or inconsistent output counts as incorrect. English faithfulness uses the [existing rubric](DIRECT.md). Qualified cases require an interpretation or domain assumption and stay separate. A previous review carries over only for the identical question ID and SHA-256 of the entire generated text. New readings use the English and output without the reference FOL or verdict. This is an AI review with previous exposure to the task and some outputs, without independent human validation.

The 288 outputs cover 126 distinct question and translation pairs. Of these, 120 had previously recorded readings. The [six additional readings](binary.tsv) cover one new translation at the initial checkpoint and five more from GRPO. The GRPO endpoint matched 90 previously reviewed texts and one of the newly reviewed initial SFT outputs.

From the project root, source `env.sh`. The CPU-only commands below verify the saved experiment and regenerate the tables. The [single-run entry point](../../supervision/binary_grpo.py) for a new workspace is `python -m supervision.binary_grpo run`. It requires the saved initial adapter, continued SFT baseline, and archived rollout bank.

```bash
python -m supervision.binary_grpo audit
python -m paper.faithfulness.binary pending
python -m paper.faithfulness.binary report
python -m paper.faithfulness.binary_diagnostics
```
