# ProverQA with two sources of formalizations

The [original release](https://huggingface.co/datasets/opendatalab/ProverQA/tree/main) has 6,500 question records. Only the 1,500 in the three difficulty files include formalizations. The [generator](https://github.com/opendatalab/ProverGen/blob/main/utils/augmentor.py) builds formal representations internally. The 5,000 public training examples have natural language, an explanation and an answer. A formula reconstructed from this material is a candidate annotation. Report its provenance even when it gives the right answer.

## Which questions can we use?

| Training source | Questions | Formula gives supplied verdict | Passed screening | No caveat recorded |
|---|---:|---:|---:|---:|
| Original ProverQA | 1,050 | 955 | 925 | 626 |
| ProverGen training file | 5,000 | 3,677 | 3,400 | 1,871 |
| Total | 6,050 | 4,632 | 4,325 | 2,497 |

All 6,050 training records are preserved. The default training list has **4,325 distinct contexts**. Its answers are 1,679 True, 1,679 False and 967 Unknown. A two-option question has a True or False source label and still permits a three-way solver prediction. The model sees the English premises and query without the choices.

The original pool was 500 questions per difficulty. [Our seed-0 split](labels.py#L66) reserved 100 per difficulty for test and 50 for development. We kept those exact IDs and all original answer fields. The 5,000 additional records enter training only. Of these, 3,199 use three answer options and 1,801 use two. There are 31 empty contexts and six repeated nonempty contexts after normalizing case, punctuation and premise order. All 6,500 normalized context–question pairs are distinct. No full nonempty context overlaps the held-out splits. The extra filter for shared **individual sentences** excludes even some coincidental matches. Similar templates and paraphrased problems may remain.

For the [GRPO study](../paper/faithfulness/VERDICT_CURVE.md), excluding both original SFT sets removes 53 of the 4,325 eligible questions. The previous 32 questions are a subset of the 64. The 4,272 remaining prompts are shuffled once. Each experiment starts from its own frozen SFT adapter. The first 16, 64, 256 or 1,024 prompts form the respective budgets for both starts. The largest group has 203 original and 821 additional examples, including 296 binary-choice questions.

## What the audit establishes

1. The earlier [normalization](CLEAN.md) preserved solver outcomes. This pass checks meaning against English. The [review](proverqa_recheck.py) and [specific edits](proverqa_recheck.tsv) change 593 of 17,345 original premises and queries in 365 documents, including 270 train, 28 development and 67 test. A conjunction that belongs in the condition of a rule sometimes appeared on the other side of the arrow. Other fixes include hidden negation, mixed-up entities and disjunctions that incorrectly prohibit overlap.
2. GPT-6.3 Astra reviewers and the primary assistant wrote and checked the [conditional](provergen_if.py), [general](provergen_general.py), [ground](provergen_ground.py) and [lexical](provergen_terms.py) rules for the additional data. They used [sentence readings](provergen_general.tsv), [targeted corrections](proverqa_expanded.tsv) and [within-question aliases](provergen_link.tsv). This is a program-assisted annotation effort with targeted review. No human reviewer independently validated the 6,500 translations. The additional 5,000 records contain 58,099 premises plus 5,000 queries under the sentence splitter.
3. The translator takes only the English. During development, disagreements with the answer and examples from the supplied explanations helped identify missed paraphrases. For some disputed records, we inspected candidate alias pairs where a merge would make the answer decidable and checked the proposed readings before adding rules. Source agreement is therefore a diagnostic with selection bias. The training pipeline receives no explanations.
4. We parsed and solved every candidate with a SAT solver and checked each verdict with Z3. The second implementation uses an independent parser for ordinary queries. Quantified queries and inconsistent theories also receive direct first-order Z3 checks. Empty contexts have no premises, and the SAT implementation uses an internal tautology for that check. No synthetic premise appears in the archive. Where a statement about possibility cannot be faithfully expressed, the candidate can contain a tautology to avoid asserting a new constraint. Such records carry an exclusion flag. The candidate file includes disputed examples for inspection.
5. Of 1,418 training disagreements, 1,402 yield Unknown, 12 yield a different definite verdict and four have inconsistent premises. Both undertranslation and unreliable source examples are possible. For instance, ProverGen index 4467 explicitly describes Averie as compassionate while the supplied answer denies it. All four inconsistent training records are excluded. An additional 307 solver-consistent records are excluded by the [risk and overlap filters](proverqa_expanded.py). See the [manifest](../data/proverqa_expanded_v1/manifest.json) for overlapping flag counts.

The reviewed formulas give the source verdict on 140/150 development questions and 279/300 test questions. Those counts describe data checks. No model was scored on test. The historical SFT checkpoints and the held-out verdict targets retain their previous labels. Of the 32, 64 and 128 original SFT problems, 7, 15 and 30 have some formula revision, respectively, and 4, 8 and 11 now yield a different answer under the new reading.

A question can pass screening and retain caveats, including an assumed domain or a bare “either … or.” Even a case with no recorded caveats can contain a mistake. The screen depends on FOL and can favor questions whose references are easier to translate. **Only the GRPO stage uses verdicts alone.** Count the reference construction and screening overhead separately when discussing end-to-end annotation costs.

## Blinded English audit

A separate GPT-6.3 Astra reviewer read every premise and query for a simple random sample of 60 screened training records. Python's random shuffle with seed 7301 selected the sample from the eligible ID file. The reviewer saw English and FOL, with the source ID, answer, explanation, eligibility flags and solver output hidden. Strict credit requires every claim. Material assumptions about the domain, exclusivity, modality or synonyms count as qualified. A clear error anywhere fails the example.

| Sample | Faithful | Qualified | Error |
|---|---:|---:|---:|
| Original records | 13 | 5 | 0 |
| Reconstructed records | 29 | 11 | 2 |
| Total | 42 | 16 | 2 |

These are [one AI reviewer's judgments](../paper/faithfulness/proverqa_spot.tsv) on the frozen first version. Both errors promoted English descriptions to conditional rules. We revised three premises in two records in the [screened release](../data/proverqa_release_v1/train/fol.jsonl). In ProverGen 168 Bear is described as a master arithmancer, so the formula now asserts that property. In 1860 the original text asserts open expression of emotion by Mariam and Travis and suggests confidence and respect for honesty. The revised readings keep the asserted behavior and represent its evidential force separately. The SAT solver and Z3 confirmed the two original verdicts after revision. No training prompt, source verdict or inclusion decision changed. The corrected formulas have no second blind rating.

## Files and reproduction

The [ZIP archive](../data/proverqa-expanded.zip) contains the full first version in `frozen/`, the 4,325 selected examples with the two post-audit changes in `screened/train/`, the pre-edit ratings, a list of excluded IDs and caveats, a change log and SHA-256 checksums. Use the screened folder for new work. Do not treat all 6,050 rows in the frozen training split as verified gold.

In [the bank](../data/proverqa_expanded_v1), join `prompts.jsonl`, `fol.jsonl`, `verdicts.jsonl`, `alignment.jsonl` and `audit.jsonl` by `id` within each split. For ProverGen the number in the ID is the zero-based row in the public training JSON. The ordered formulas consist of the premises and a separate `conclusion`. The audit stores the solver verdict in `prediction`. The supplied label stays in `verdicts.jsonl`. Use [eligible_train_ids.json](../data/proverqa_expanded_v1/eligible_train_ids.json) to select the screened view. The full archive and the prior normalized bank are separate.

Run from the verifier_lab root with the source data and normalized bank present. The default command emits a preview under `runs/provergen/preview`. Certification also runs independent solver checks and writes the versioned data directory.

```bash
source env.sh
python -m supervision.proverqa_expanded --certify
python -m supervision.proverqa_release
python -m unittest supervision.test_proverqa_expanded
```
