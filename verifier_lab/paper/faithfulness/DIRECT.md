# Do the student formulas preserve the English?

I read all 192 saved greedy SFT outputs against the original English. The two checkpoints received the same 96 development problems from seed 73, with 1,723 English premises and 96 queries in total. On 64 problems the outputs were identical, so I read each shared translation once. I checked both versions of the other 32 problems, including every changed line. That covers 128 distinct translations. No reserved test examples or additional model generations were used.

[Open the offline reader](../../runs/flops/s73/audit/index.html) · [Read all 192 judgments](direct.tsv) · [Download English, generations and scores together](../../runs/flops/s73/audit/translations.csv)

| SFT training problems | Dataset | Faithful | Qualified | Error | Correct verdict | Errors among correct verdicts |
|---:|---|---:|---:|---:|---:|---:|
| 768 | ProofWriter | 30 | 0 | 2 | 32/32 | 2/32 |
| 768 | ProntoQA | 31 | 0 | 1 | 32/32 | 1/32 |
| 768 | ProverQA | 14 | 10 | 8 | 27/32 | 3/27 |
| **768** | **All** | **75** | **10** | **11** | **91/96** | **6/91** |
| 192 | ProofWriter | 28 | 0 | 4 | 32/32 | 4/32 |
| 192 | ProntoQA | 31 | 0 | 1 | 32/32 | 1/32 |
| 192 | ProverQA | 13 | 6 | 13 | 25/32 | 7/25 |
| **192** | **All** | **72** | **6** | **18** | **89/96** | **12/89** |

The larger run had seven fewer errors on these same prompts. Five errors became faithful, four became qualified and two previously faithful translations acquired errors. These are paired descriptive counts. The two sizes also received different total compute budgets, so this comparison cannot isolate the effect of data alone.

## How I read each output

I compared the original English directly with the saved formula text, hiding the reference FOL, verdicts and scores during this pass. I had previously seen the [reference audit](README.md). This is one AI review without independent human validation or blinding to training size. The notes give specific evidence for each judgment. P numbers refer to the English premises in order.

- **Faithful** means every claim and the query survive under the task's ordinary conventions. I accepted consistent aliases, spelling variants, logical rewrites, and merging sentences when meaning was preserved. In ProverQA easy 297 the smaller run conjoins a fact about Samuel under a universal quantifier. The fact is independent of the variable, so the meaning is unchanged over a nonempty domain. This still violates the one-line-per-premise instruction.
- **Qualified** means a material interpretation or domain assumption is needed. This includes bare “either … or”, unexpressed restrictions to a profession or species, and uncertain synonym links. I kept these cases separate from both the faithful and error counts.
- **Error** means at least one claim changes under my reading. A redundant or irrelevant premise still counts. I checked subjects, argument order, negation, connective scope, binding and predicate reuse across the story. Consistent abbreviations are fine. Changing the field of expertise, replacing a conjunction with an undefined atom, or using two symbols for the same repeated phrase counts as an error.

I used signed one-way rules and distinct attributes in ProofWriter, distinct invented kinds in ProntoQA, and the benchmark's atemporal reading of ordinary actions and abilities in ProverQA. I allowed a general human domain for stories about people. A rule about scientists, for example, requires an additional assumption if it quantifies over everyone.

The query column evaluates the statement itself, including who it names. I counted broken links across premises and the query against the whole translation. The only standalone query error was ProverQA hard 478 at 192. “The Silent Patient, Dayana” became a fresh constant, `Silent_Patient`, disconnected from Dayana. At 768 all 96 queries read correctly in isolation.

## Six right answers with an error at 768

| Problem | What changed |
|---|---|
| ProofWriter AttNeg-OWA-D5-56 Q1 | P11 tests whether Dave is red instead of smart. The question asks about Harry. |
| ProofWriter RelNeg-OWA-D5-224 Q3 | P12 replaces kind with nice. The tiger question survives. On the same premises, Q17 about the mouse changes from Unknown to False. |
| ProntoQA validation 30 | P17 restricts a rule about wumpuses to vumpuses. The question concerns Max's color. |
| ProverQA medium 303 | P1 transfers Bryson's rule to Rio. The predicate for building devices also changes spelling between P4 and the query. |
| ProverQA medium 486 | P11 replaces workshop participation with conference presentation. P6 and P9 prohibit doing both activities. |
| ProverQA hard 147 | P8 says two traits are mutually exclusive. XOR also requires at least one. Together with P9, the formula forces Ashton to work well under pressure. The English permits neither trait. |

## Where the checks disagree

At 768, structural match and direct faithfulness both total 75, with **71 cases in common**. Four matches depend on assumptions about residence, scientists, dinosaurs or entomologists. Four faithful translations missed structural match, ProverQA easy 437, medium 225, hard 287 and hard 207. Easy 437 explicitly permits both activities. Both students used inclusive OR and the reference used XOR.

Of the 82 translations that agreed line by line with the reference at 768, I rated 74 faithful, seven qualified and one erroneous. The six errors with correct verdicts in the earlier reference comparison and in this review differ by one case each. Hard 147 agrees with the reference but strengthens the English. Hard 291 separates “has experience” from “is experienced”. The reference treats these as synonyms. I marked this qualified because the latter can imply a higher level of experience.

The ten qualified cases at 768 are all in ProverQA. Four use bare “either … or” (easy 69 and 450, hard 481 and 455). Two more assume a restricted domain (medium 230 and 59). The other four involve city residence (medium 127), the field of expertise (medium 354), experience (hard 291) and interactions with patients (hard 478). Hard 481 also assumes a dinosaur domain.

At 192, ProverQA hard 194 passed structural match and reference agreement. P3 describes practical experience and marine knowledge as “not necessarily related”. I read that as allowing both. The student and reference both use XOR. With the original premises, Payton has practical experience, so XOR excludes knowledge. P8 then forces passion for research. Replacing only P3's `⊕` with `∨` changes the negative passion query from **False** to **Unknown**. This is a sensitivity check on my reading. It leaves the saved score and dataset untouched.

## Reproduce the counts

Run `source env.sh`, `python -m paper.faithfulness.export` and `python -m unittest paper.faithfulness.test_review` from the repository root. The code verifies the English and output file digests, joins every recorded reading by problem ID and training size, and recomputes the solver and reference checks. The tests also replay the one-operator change in hard 194. The reading judgments themselves are recorded annotations.
