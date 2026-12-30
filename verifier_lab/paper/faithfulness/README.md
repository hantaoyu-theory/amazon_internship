# Comparing student formulas with the reference

[Compare continued SFT, SFT + RL and SFT + OPD against the same English](PAIRED.md) · [Side-by-side reader](../../runs/flops/s73/audit/paired.html)

For the separate [direct reading of every student translation against the English](DIRECT.md), see the [192 case judgments](direct.tsv). The reference comparison below and the English review each found six errors among the 91 correct verdicts at 768. Five of those cases overlap. The direct review flags a strengthened rule in ProverQA hard 147 and treats the synonym question in hard 291 as unresolved.

I compared the saved greedy development outputs from the two SFT checkpoints with their references. Both saw the same 96 held-out prompts, 32 per dataset. The 768-problem model got 91 verdicts right. **Six of those 91 translations changed at least one premise.** Seven other correct answers failed structural matching because of equivalent rewrites of the reference. These are exploratory judgments on seed 73. No new model or test-set evaluation was used.

[Inspect the English and both translations](../../runs/flops/s73/audit/index.html) · [Case data](../../runs/flops/s73/audit/translations.csv) · [Follow-up answers](../../runs/flops/s73/audit/proofwriter_replay.csv)

| Training problems | Dataset | Correct verdict | Structural match | All lines agree with the reference |
|---:|---|---:|---:|---:|
| 768 | ProverQA | 27/32 | 14/32 | 21/32 |
| 768 | ProofWriter | 32/32 | 30/32 | 30/32 |
| 768 | ProntoQA | 32/32 | 31/32 | 31/32 |
| **768** | **Overall** | **91/96** | **75/96** | **82/96** |
| 192 | ProverQA | 25/32 | 12/32 | 14/32 |
| 192 | ProofWriter | 32/32 | 28/32 | 28/32 |
| 192 | ProntoQA | 32/32 | 31/32 | 31/32 |
| **192** | **Overall** | **89/96** | **71/96** | **73/96** |

## What the metrics measure

A correct verdict means the solver returns the source answer to this question. [Structural match](../../supervision/fidelity.py) compares the ordered syntax trees for every premise and the query after assigning identifiers to predicates and constants in order of first appearance. Bound variables use their binding positions. The mapping must stay consistent across the problem, and the translation must execute. The scorer ignores whitespace and redundant parentheses. It can miss a wrong word if its reuse pattern is unchanged. It can reject a valid paraphrase that changes the tree.

The last column uses a stricter check on name meaning and allows logical rewrites. For ProverQA, I compared the English, reference and generation, then recorded [per-problem name mappings and judgments](review.json). I used spelling similarities to suggest candidate alignments and reviewed them in context. Distinct model predicates must stay distinct within a translation. Z3 checks whether each aligned sentence could differ in truth value from its reference under any interpretation. The other premises cannot excuse a bad sentence. For ProofWriter and ProntoQA, a [separate template parser](controlled.py) reconstructed all 1,432 premise and query formulas directly from the English and confirmed the references. The audit checks the generated signed facts and rules against those forms in the source vocabulary. This preserves ProofWriter's rule semantics.

**Reference agreement is a proxy for English faithfulness.** The benchmark makes domain assumptions and sometimes loses nuances. For example, in ProverQA hard 147 both versions use XOR for “mutually exclusive”, which can mean only “at most one”. In medium 354 both collapse expertise in archaeology into general expertise. The mappings and language judgments were made after seeing these outputs, without independent human review. They should stay separate from the original scores. The two sizes also have different total compute budgets.

## The 16 correct verdicts that missed structural match at 768

| Cases | What changed | Assessment |
|---|---|---|
| ProverQA easy 450, medium 225 and 354, hard 287, 478 and 207 | Reordered operands of commutative connectives or regrouped conjunctions | Six equivalent rewrites under the reviewed vocabulary |
| ProverQA hard 147 | Premise 11 changes `(A ∧ B) → C` to `A → (B → C)` | Equivalent under classical logic |
| ProverQA easy 437 | The text explicitly allows both actions. The model uses OR and the supplied reference uses XOR. | The model better preserves the sentence |
| ProverQA easy 69 and hard 455 | Bare “either … or” leaves exclusivity unclear | Ambiguous. In easy 69 a separate fact rules out one option, so the theories agree in context. |
| ProverQA medium 303 | Assigns Bryson’s rule to Rio and splits a predicate | Error |
| ProverQA medium 486 | Replaces participating in workshops with presenting at conferences | Error |
| ProverQA hard 291 | Uses separate predicates for having experience and being experienced | Error under the intended shared vocabulary |
| ProofWriter AttNeg-OWA-D5-56, Q1 | Replaces smart with red in a rule about Dave. Harry’s size is a separate fact. | Error |
| ProofWriter RelNeg-OWA-D5-224, Q3 | Replaces kind with nice, which are separate properties in this task | Error |
| ProntoQA validation 30 | Restricts a rule about all wumpuses to vumpuses | Error |

Across all 96 outputs, 65 match the reference text exactly, 10 use consistent name changes, and 7 have equivalent rewrites. Of the other 14, I judged 11 to contain errors, two to be ambiguous and one to better reflect the English than its reference. All 96 queries agree under the reviewed vocabulary. The line differences are in the premises.

## A changed answer on the same facts

ProofWriter RelNeg-OWA-D5-224 asks whether the tiger is big. The model correctly derives that the tiger is big because it chases the lion. Another rule says that something visiting the dog **and kind** visits the mouse. The model replaces **kind** with **nice**. The dog is nice, chases the lion, is therefore big, and visits the dog. The changed rule now implies the dog visits the mouse, which implies the mouse is red. On the source's Q17, “The mouse is not red”, the generated premises yield **False** and the source answer is **Unknown**.

I reused each ProofWriter translation with the other official query formulas for that context, omitting the original literal and its negation. The 768-problem model got 634/635 right across 32 contexts. The 192-problem model got 633/635 right. Its two misses are the positive and negative versions of one query. These are correlated probes of the translated premises. The solver receives the source query, so this check does not evaluate new model-generated queries. The absence of a failing probe cannot certify every translated sentence.

## Reproduction

From the verifier_lab root, run `source env.sh` and `python -m paper.faithfulness.export`. The review is bound to the two saved generation files by SHA-256. The output directory is `runs/flops/s73/audit/`. The reader works offline. The original references, scores and training pipeline are unchanged.
