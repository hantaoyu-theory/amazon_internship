# Three autoformalization datasets with consistent predicate names

Each question has a stable ID, its English premises and statement, one reference FOL translation, and a separate source verdict. The files cover all 78,622 questions in the original local supervision bank. The source dataset versions are recorded in the original manifest. The 192-question study uses only the training IDs listed in the experiment design.

| Source | Train | Dev | Test | References renamed | Questions with changed verdict |
|---|---:|---:|---:|---:|---:|
| ProverQA | 1,050 | 150 | 300 | 1,200 | 0 |
| ProofWriter depth 5, open world | 36,902 | 10,190 | 20,030 | 33,600 | 0 |
| ProntoQA | 9,000 | 200 | 800 | 0 | 0 |

## Files

The bank is under `data/supervision_baseverb_v2/<dataset>/<split>/`. Join `prompts.jsonl`, `fol.jsonl`, `verdicts.jsonl` and `audit.jsonl` by `id`. The `audit.jsonl` records the original solver checks. The new manifest counts verified questions, changed references, distinct predicates and blocked collisions, and gives SHA-256 hashes. The `renames.jsonl` files list the original-to-clean name maps for changed contexts, keyed by `world`. All questions in one world share the same renaming. Unchanged contexts need no entry.

## Convention

The same deterministic function handles references and generated text. It changes predicate tokens only, keeps constants and variables fixed, normalizes case, and drops leading copulas and articles. ProverQA uses a rule for converting a third-person verb at the start of a predicate to its base form, with spelling exceptions. It also removes internal articles. ProofWriter uses base verbs for its six relations. ProntoQA keeps its existing singular kind names. For example, `appreciates_tradition` becomes `appreciate_tradition`, `is_a_scientist` becomes `scientist`, and `visits` becomes `visit`. The rules preserve `kind` and `nice` as separate symbols.

If multiple distinct predicates in the same document would map to the same name, the ambiguous names remain distinct. This prevents the checker from silently joining disconnected rules and facts. No reference in the bank triggered this safeguard. The builder verified exact inverse renaming of every premise and query, idempotence, and all original verdicts under each dataset's own solver. These checks guarantee a reversible change of vocabulary. Natural-language ambiguity, other synonyms, and pre-existing translation errors may remain.

The rule design used predicate vocabulary inspections across the dataset splits, including aggregate held-out naming checks. No model was evaluated on the reserved test set. No test gold or verdict is supplied to the trainer.

## Loading and verification

From the extracted archive root, run `python -m supervision.clean_names` to verify the bank. The data reader uses `python-sat` and the equivalence checker uses `z3-solver`. For the local Python reader, explicitly set the data path to the clean bank.

```python
from supervision import benchmark, clean_names, naming, binary_reward

benchmark.ROOT = clean_names.CLEAN
examples = benchmark.dataset("proverqa", "train", 64, "sft", seed=73)
gold = examples[0]["reference"]
candidate = naming.clean_text("proverqa", gold)
assert binary_reward.check("proverqa", gold, candidate)[0] == 1
```

The raw data, original bank and its model runs remain separate. To rebuild from the original local bank in a fresh workspace, use the same verification command with `data/supervision` present and the clean destination absent.
