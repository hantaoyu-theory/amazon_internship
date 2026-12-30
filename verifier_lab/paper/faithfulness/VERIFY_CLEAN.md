# Did continued SFT and GRPO produce identical results?

[Compare the trained policies](../../runs/clean192/s73/verification/review.html) · [All translations and ratings](../../runs/clean192/s73/verification/translations.csv) · [Per-question differences](../../runs/clean192/s73/verification/counts.json) · [Original report](CLEAN.md)

**The two methods tie on verdict accuracy and English faithfulness. Their translations differ.** The original checkpoint loading and counts reproduce exactly. The evaluation had one consequential precision issue. It merged the final LoRA adapter into BF16 weights. Keeping the adapter active, as during training, changes the strict equivalence score by one question and changes the distribution of faithful translations across datasets.

## Results with the final adapter active

The comparison uses seed 73, 192 training questions, and the same 96 development prompts. Both continuations started from the same three-epoch SFT checkpoint. Its row provides a lower-compute check on how much the continuations changed. No model was retrained or evaluated on the test split.

| Checkpoint | Estimated FLOPs (10¹⁵) | Verdict correct | Faithful to English | Z3 equivalent | Structural match |
|---|---:|---:|---:|---:|---:|
| Shared initial SFT | 2.1194 | 89/96 | 72/96 | 66/96 | 72/96 |
| Continued SFT | 4.8023 | 88/96 | 72/96 | 67/96 | 72/96 |
| SFT + GRPO | 4.7983 | 88/96 | 72/96 | 66/96 | 72/96 |

| Dataset | SFT verdict | GRPO verdict | SFT faithful | GRPO faithful | SFT Z3 | GRPO Z3 |
|---|---:|---:|---:|---:|---:|---:|
| ProverQA | 24/32 | 24/32 | 12/32 | 12/32 | 7/32 | 6/32 |
| ProofWriter | 32/32 | 32/32 | 28/32 | 29/32 | 28/32 | 29/32 |
| ProntoQA | 32/32 | 32/32 | 32/32 | 31/32 | 32/32 | 31/32 |

**Why the totals tie.** The two continuations produced different translations on 17 questions. They answered exactly the same 88 questions correctly. Their solver predictions differed on ProverQA medium 354 only. Continued SFT predicted True and GRPO predicted Unknown. The source answer was False. Both lost ProverQA hard 86 compared with the initial checkpoint. Both wrote `adapted` where a rule had established `adaptable`. The correct True verdict became Unknown.

GRPO gained two faithful translations on ProofWriter and lost one there and one on ProntoQA. All four still led to correct verdicts.

| Question | Change from continued SFT to GRPO |
|---|---|
| ProofWriter RelNeg-OWA-D5-183 Q11 | Restored a rule for anyone who likes the mouse. SFT restricted it to the squirrel. |
| ProofWriter RelNoneg-OWA-D5-584 Q19 | Corrected the target of the cat's chase to the bear. |
| ProofWriter AttNoneg-OWA-D5-370 Q7 | Omitted the rule that quiet people are round. |
| ProntoQA validation 196 | Omitted the rule that every lorpus is a wumpus. |

GRPO changed the decoded text on only 3 of 96 questions relative to the initial checkpoint. Continued SFT changed 17. This count uses decoded text only. Different token sequences can decode to the same text. The small number of changed outputs is consistent with sparse GRPO updates, but this audit cannot isolate their cause. This is a single seed on previously inspected development data.

## What the replay verified

- **Weights.** The [independent loader](../../supervision/verify_clean_models.py) constructed every merged projection directly from the saved LoRA matrices and the pretrained model. All 310 parameter tensors matched the original loader for each checkpoint. The shared start and the two final adapters have distinct checksums. [Weight audit](../../runs/clean192/s73/verification/weights.json)
- **Updates.** The final adapter for each method matches its last saved batch. Each of the 31 SFT batches changed the weights. GRPO made 18 updates across 9 of 10 batches. Batch 6 had zero advantages throughout and left the weights unchanged. The [training audit](../../runs/clean192/s73/verification/training.json) reproduced all 924 binary rewards, the 26 mixed groups on 25 unique questions, and both FLOP totals from the logs. It also checked the reference digest, training IDs and separation from development prompts.
- **Evaluation.** Replaying the original merged checkpoints reproduced every saved translation and token count. The [independent recount](verify_clean.py) joined results by question ID, verified the original CSV rows and summaries, and checked verdicts with a separate parser and Z3 encoding. It checked binary equivalence by grounding each paired formula over its constants and an extra witness in this universal one-variable fragment.
- **Faithfulness.** Ratings were linked through question ID and translation hash. Previously checked naming changes were verified against the old text and their inverse maps. The [ten additional reviews](verification.tsv) cover previously unseen outputs from the replay. This is an AI assessment using the [English rubric](DIRECT.md), without independent human validation. Structural match is a separate automated comparison of ordered syntax trees up to consistent renaming.

## What changed with precision

The [original loader](../../generate.py) merged the common initial adapter and then the continuation adapter into BF16 model weights. Both methods trained on the already merged common start. During updates and GRPO sampling the final adapter remained active, applying the low-rank product separately. The audit preserved that common start and evaluated the saved continuation adapters without merging them.

| Effect of the final BF16 merge | Continued SFT | SFT + GRPO |
|---|---:|---:|
| Fraction of targeted weight entries that changed | 21.09% | 1.69% |
| Norm of the applied weight change divided by the original update norm | 83.69% | 25.07% |
| Translations changed by the merge | 8/96 | 3/96 |
| Predicted verdicts changed by the merge | 0/96 | 0/96 |
| Faithfulness ratings changed by the merge | 2/96 | 0/96 |
| Z3 decisions changed by the merge | 3/96 | 0/96 |

The norm ratio measures rounding of the weight update. It does not give a percentage of learning retained. With the original merged evaluations, both methods passed 66 Z3 checks and produced different text on 10 prompts. The original merged results remain available [side by side](../../runs/clean192/s73/review.html). For evaluating the trained policies, use the active-adapter results above.

## Reproduce from the saved checkpoints

Run from the project root with the local environment active. The first command replays greedy generation on the GPU. The remaining commands verify the saved logs and outputs on the CPU. All write to the separate verification directory.

```bash
python -m supervision.verify_clean_models
python -m paper.faithfulness.verify_clean training
python -m paper.faithfulness.verify_clean pending
python -m paper.faithfulness.verify_clean report
```
