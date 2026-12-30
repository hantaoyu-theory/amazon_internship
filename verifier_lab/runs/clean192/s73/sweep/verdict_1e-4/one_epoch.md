## One epoch of SFT used 14.7% of the compute budget

| Development set | SFT at switch | Gold-FOL reward | Verdict reward |
|---|---:|---:|---:|
| ProverQA | 19 / 6 / 4 | 20 / 9 / 7 | 19 / 7 / 5 |
| ProofWriter | 29 / 18 / 17 | 31 / 26 / 25 | 28 / 18 / 17 |
| ProntoQA | 26 / 23 / 23 | 31 / 29 / 29 | 30 / 29 / 29 |

Each dataset has 32 questions. On ProofWriter, verdict reward left the faithful count at 18 and gold-FOL reward raised it to 26. That accounts for eight of the ten extra faithful translations overall. On ProntoQA, both rewards raised the count from 23 to 29.

Against the same starting checkpoint, verdict reward gained three correct verdicts and seven faithful translations. Gold-FOL reward gained eight and seventeen. On paired questions, gold-FOL reward led verdict reward by **10.4 percentage points in faithfulness** (95% interval +4.2 to +16.7) and 5.2 points in verdict accuracy (−1.0 to +11.5). The ordered Z3 gap was +10.4 points (+3.1 to +17.7).

Of the 75 questions where both policies got the answer right, seven were faithful only with gold-FOL reward and one only with verdict reward. For example, in ProofWriter AttNeg-OWA-D5-56 Q1, the text explicitly says Harry is big. Both policies returned True. The verdict-trained policy dropped the general rule that anyone quiet is smart, retaining only the narrower rule for quiet, red people. This error cannot change the answer to the given query.

## What changed in the first GRPO batch?

Each pair started from identical weights. Before the first update, both reward functions scored exactly the same four generated translations for each of 24 training questions. The same 24 questions appear at all six switches. Later samples depend on the policy and its previous updates.

After one epoch, **57 of the 96 draws passed both checks, 20 passed only the verdict check, and 19 failed both**. The learning signal depends on the four draws for each question. When all four earn the same reward, their GRPO advantages are zero. Both rewards varied on six questions, only the FOL reward varied on seven, only the verdict reward varied on four, and neither varied on seven.

I checked the English for each of the seven groups with variable gold-FOL reward and four correct verdicts. Six groups included a clear change to a claim. The other showed sensitivity to naming.

| Training question | FOL passes out of 4 | What a rejected translation changed |
|---|---:|---|
| ProverQA easy 46 | 2 | Lowercased Angelica or consistently renamed the syllabicity predicate. Both variants preserve the English. |
| ProntoQA 5074 | 3 | Made every vumpus a lempus in place of a shumpus. |
| ProofWriter AttNoneg-OWA-D5-1365 Q15 | 2 | Moved Anne's rule about being nice and white to Charlie. |
| ProofWriter AttNeg-OWA-D5-75 Q2 | 3 | Dropped the furry condition from the rough and furry rule. |
| ProntoQA 1256 | 3 | Negated the dullness rule and changed the spelling of Rex's kind. |
| ProverQA easy 6 | 3 | Omitted the exclusive alternatives about Amiri. The query asks about Corbin. |
| ProofWriter AttNoneg-OWA-D5-379 Q20 | 3 | Changed Charlie to Gary in the rule about being blue and young. |

The four groups where only verdict reward varied were all ProverQA questions with zero FOL passes. Richer supervision can also lose the ranking signal when a strict checker rejects every candidate. These are observations from the shared first batch. They cannot isolate the cause of later development differences.

[First batches](../../runs/clean192/s73/sweep/verdict_1e-4/first_batch.csv) · [Question groups](../../runs/clean192/s73/sweep/verdict_1e-4/first_groups.csv) · [One-epoch training rewards](../../runs/clean192/s73/sweep/verdict_1e-4/rollouts_e1.csv) · [Raw generations](../../runs/clean192/s73/sweep/verdict_1e-4/e1/grpo/samples.jsonl)
