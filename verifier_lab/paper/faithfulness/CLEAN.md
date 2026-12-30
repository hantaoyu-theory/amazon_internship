# Continued SFT versus binary GRPO with standardized FOL names

**Evaluation update.** The [checkpoint audit](VERIFY_CLEAN.md) reproduced the original results below and found that merging the final adapters into BF16 weights changed some translations. With the final adapters active as during training, both methods still score 88/96 on verdicts and 72/96 on faithfulness. Z3 accepts 67/96 for continued SFT and 66/96 for GRPO. Use the [active-adapter comparison](../../runs/clean192/s73/verification/review.html) for the trained policies.

## Original evaluation with merged BF16 weights

[Compare the 96 questions](../../runs/clean192/s73/review.html) · [Summary CSV](../../runs/clean192/s73/summary.csv) · [Translations and English reviews](../../runs/clean192/s73/translations.csv) · [Paired differences](../../runs/clean192/s73/comparison.json) · [Clean data archive](../../data/autoformalization-clean-names.zip)

**The two methods tied on all three development metrics.** With 192 gold translations, both answered the same 88 of 96 questions correctly. An English review found 72 faithful translations for each. The binary GRPO reward produced nonzero advantages on only 25 of the 192 training questions after the shared SFT start. This is one seed on a development set used in earlier work. The tie gives little evidence for ranking these recipes.

| Method | Estimated model FLOPs (10¹⁵) | Correct verdict | Faithful | Qualified | Error | Passed Z3 |
|---|---:|---:|---:|---:|---:|---:|
| Continued SFT | 4.8023 | 88/96 (91.7%) | 72/96 (75.0%) | 7 | 17 | 66/96 (68.8%) |
| SFT + GRPO | 4.7983 | 88/96 (91.7%) | 72/96 (75.0%) | 7 | 17 | 66/96 (68.8%) |

| Dataset | SFT verdict | GRPO verdict | SFT faithful | GRPO faithful | SFT Z3 | GRPO Z3 |
|---|---:|---:|---:|---:|---:|---:|
| ProverQA | 24/32 | 24/32 | 12/32 | 12/32 | 6/32 | 6/32 |
| ProofWriter | 32/32 | 32/32 | 29/32 | 29/32 | 29/32 | 29/32 |
| ProntoQA | 32/32 | 32/32 | 31/32 | 31/32 | 31/32 | 31/32 |

Every output parsed and executed. The models produced identical text on 86 of the 96 questions. Their predicted verdicts differed once, on ProverQA medium 354. The source verdict was False. Continued SFT predicted True and GRPO predicted Unknown. Ten of each model's 88 correct answers came from translations with a definite error.

The two changes in English faithfulness occurred on ProofWriter. Both methods got both answers right.

- On RelNeg-OWA-D5-183 Q11, continued SFT required the mouse to like itself. GRPO correctly allowed any individual to like the mouse.
- On AttNoneg-OWA-D5-370 Q7, GRPO omitted the rule that quiet people are round. Continued SFT preserved it. Anne was already explicitly round, so this omission did not affect the question about Anne.

## What changed in the data

The [naming policy](../../supervision/CLEAN.md) uses base verbs for actions, omits leading copulas and articles, and leaves distinct predicate symbols within a context separate. For example, `appreciates_tradition` and `appreciate_tradition` both become `appreciate_tradition`. The rules leave constants, arguments, connectives, signs and bound variables unchanged. They preserve distinct attributes such as `nice` and `kind`. ProntoQA already uses singular names for its invented categories.

| Dataset | Questions | Renamed references | Changed among the 64 training references |
|---|---:|---:|---:|
| ProverQA | 1,500 | 1,200 | 52 |
| ProofWriter | 67,122 | 33,600 | 23 |
| ProntoQA | 10,000 | 0 | 0 |
| Total | 78,622 | 34,800 | 75 |

The [manifest](../../data/supervision_baseverb_v2/manifest.json) records the split counts, checksums and solver audit. Every renamed formula was reversible. All source verdicts survived re-execution, including under ProofWriter's signed forward rules. The naming rules were informed by the vocabulary audit across splits. Only the 192 selected training references went to the model. No test generations or test scores were used.

The [vocabulary counts](../../runs/clean192/s73/lexicon.json) track a specific issue, pairs of names differing only by adding an s to the first word. Across the 1,500 ProverQA questions, the count fell from 694 to zero. Across the 64 ProverQA training items it fell from 14 to zero. This does not resolve arbitrary synonyms, omitted words, naming conventions outside the rules or incorrect reference logic.

## Matched comparison

We trained a new Qwen3-1.7B rank-16 LoRA adapter for three epochs using the [same 192 question IDs](../../runs/clean192/s73/design.json) as before. Each English context occurs once in the training pool. Both methods start from the identical saved adapter, with the same student prompts, batch size limits and seed 73. The initial 96 supervised steps cost 2.1194 × 10¹⁵ estimated model FLOPs. Each continuation has a target of 2.6806 × 10¹⁵ more. The estimate charges for all model passes and excludes CPU solver work, evaluation and checkpoint writes.

- Continued SFT optimizes masked completion likelihood on the cleaned gold formulas. The input prompt contributes no target tokens.
- GRPO samples four translations per prompt. The same naming rules are applied to student outputs before checking. A rollout earns one if every premise in order and the query separately pass the [Z3 equivalence check](../../supervision/binary_reward.py). A counterexample, malformed output or mismatched formula count earns zero. There is no partial credit, verdict reward or teacher. A candidate using two different names for the same property cannot silently merge them during normalization.

Both continuations use the [existing optimizer and stopping protocol](../../supervision/README.md). Every continuation batch has a saved adapter. Evaluation uses only the final checkpoints, with one greedy generation per development question and no model selection. Solver accuracy compares the executed output with the held-out verdict. Faithfulness follows the [English review rubric](DIRECT.md), with qualified cases reported separately. Z3 agreement measures compliance with the cleaned reference.

Total model FLOPs differed by 0.082%. Both methods revisited all 192 questions. The difference in training steps reflects the cost of sampling and scoring GRPO rollouts. These counts exclude the shared three epochs.

| Continuation | Visits | Passes over 192 prompts | Batches | Optimizer steps | Initial learning rate |
|---|---:|---:|---:|---:|---:|
| [Continued SFT](../../runs/clean192/s73/continued_sft/audit.json) | 729 | 3.80 | 31 | 31 | 0.00006 |
| [Binary GRPO](../../runs/clean192/s73/binary_grpo/audit.json) | 231 | 1.20 | 10 | 18 | 0.000005 |

## How often did GRPO get a learning signal?

For each prompt, GRPO centered the four binary rewards on their group mean. When all four matched or all four failed, the advantages were zero. Of the 231 groups, 173 were all correct under the reference check and 32 were all wrong. Only **26 groups (11.3%)** supplied nonzero advantages. One question contributed twice. This left only **25 distinct questions (13.0%)** contributing to the GRPO updates, even though the model had seen all 192 gold translations in SFT.

| Training dataset | Rollouts passing Z3 | All four passed | All four failed | Mixed groups | Distinct questions with a mixed group |
|---|---:|---:|---:|---:|---:|
| ProverQA | 153/308 | 28 | 31 | 18 | 17/64 |
| ProofWriter | 304/308 | 73 | 0 | 4 | 4/64 |
| ProntoQA | 300/308 | 72 | 1 | 4 | 4/64 |
| Total | 757/924 | 173 | 32 | 26 | 25/192 |

The [rollout audit](../../runs/clean192/s73/diagnostics.json) reproduced all 924 rewards. Of the 167 failures, Z3 found 148 counterexamples. Nine translations failed to parse or validate and ten had the wrong formula count. Six mixed groups had only predicate renamings among their failures, all on ProverQA. In the earlier run that count was 16 of 29. A changed name can change the meaning, so the count alone does not measure incorrect rejections. Both training targets and reward preprocessing changed between runs.

## Did the naming check work?

On the [previous run's frozen 1,020 rollouts](../../runs/clean192/s73/old_rescored.json), applying the rules to both sides accepted 39 additional translations and retained all 794 previous passes. The number of mixed groups where all failed candidates differed from gold solely by consistent predicate renaming fell from 16 to 5. Eleven mixed groups became uniform and 12 previously uniform groups became mixed. This comparison holds generations fixed. It measures changes in the reward, independently of training dynamics.

The remaining mismatches include `pay_attention_details` versus `pay_attention_to_details`, and `kittenish` versus `kittenish_personality`. An unrestricted one-to-one symbol mapping could also accept genuine changes in meaning. The naming rules therefore only handle specified spelling and grammatical variants.

In the new run, normalization changed 14 of 924 generated training strings and turned two rejections into passes. The naming rules left all 192 development outputs unchanged. On ProverQA easy 157, both wrote `appreciate_tradition(Maximiliano)` and passed. The earlier strict check had rejected this spelling. Each model now passed Z3 on 6 of 32 ProverQA questions, up from zero in the earlier comparison. This change in reference agreement did not translate into higher verdict accuracy or English faithfulness on ProverQA.

## When do Z3 and the English review disagree?

For each method, Z3 accepted 65 faithful translations and one qualified translation. It rejected seven faithful ones, all on ProverQA. Five of the seven involved a choice of predicate or entity name. For example, both models used `stumble_on_new_opportunities` consistently where the reference used `stumble_upon_new_opportunities`. Two other cases illustrate limits of the reference and the alignment rule.

- Easy 297 combines two premises in a single universally quantified sentence. The added fact about Samuel is independent of the variable, preserving the meaning over a nonempty domain. The checker requires one formula per premise.
- Easy 437 says that doing both activities is possible. Both models used inclusive OR, which matches the English. The reference uses XOR. The naming cleanup preserved this pre-existing error.

The 192 evaluated outputs contain 106 distinct question and translation pairs. Prior English reviews covered 57 identical texts. Another 21 differed only through [checked one-to-one predicate changes](../../runs/clean192/s73/name_changes.json). I inspected those maps and [read the remaining 28 translations](clean.tsv) directly against their English, with reference FOL, model identity and scores hidden during this pass. This is an AI review with previous exposure to these tasks. There is no independent human validation.

## Verification

The archive contains the three cleaned datasets, source metadata, mapping records, frozen experiment IDs and a reader. The original bank and earlier [fixed-vocabulary experiment](BINARY.md) remain intact. The [training entry point](../../supervision/clean_run.py) targets just the two requested continuations. From the repository root with the local environment active, these commands verify the saved runs and regenerate the diagnostics and development comparison.

```bash
python -m supervision.clean_names
python -m supervision.clean_run audit initial
python -m supervision.clean_run audit sft
python -m supervision.clean_run audit grpo
python -m paper.faithfulness.clean_diagnostics --archive
python -m paper.faithfulness.clean_diagnostics
python -m paper.faithfulness.clean prepare
python -m paper.faithfulness.clean report
```
