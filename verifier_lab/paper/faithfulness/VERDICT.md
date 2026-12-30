# When does a gold-FOL reward help after SFT?

**The reward mattered most after one epoch of gold-FOL SFT.** From 47 faithful translations, GRPO reached 54 using verdicts and 64 using gold formulas. A second epoch of SFT alone reached 70 at just 29.4% of the target compute. In this setting, the biggest gain came from showing the model the same 192 translations a second time.

[Figure](../../runs/clean192/s73/sweep/verdict_1e-4/rewards.png) · [PDF](../../runs/clean192/s73/sweep/verdict_1e-4/rewards.pdf) · [All results](../../runs/clean192/s73/sweep/verdict_1e-4/comparison.csv) · [By dataset](../../runs/clean192/s73/sweep/verdict_1e-4/checkpoints.csv) · [Compare the translations](../../runs/clean192/s73/sweep/verdict_1e-4/review.html)

## Six switches and a shared SFT control

Each cell gives **correct solver verdicts / faithful English translations / ordered Z3 passes** out of the same 96 development questions. Each GRPO pair started from the SFT checkpoint in its row. The SFT checkpoint consumed only the indicated fraction of the target. Both GRPO endpoints and the continued-SFT control used the full budget to within 1%.

| SFT epochs | SFT / GRPO target (%) | SFT at switch | Gold-FOL reward | Verdict reward |
|---|---:|---:|---:|---:|
| **1** | **14.7 / 85.3** | **74 / 47 / 44** | **82 / 64 / 61** | **77 / 54 / 51** |
| 2 | 29.4 / 70.6 | 88 / 70 / 64 | 84 / 69 / 68 | 84 / 68 / 66 |
| 3 | 44.2 / 55.8 | 89 / 72 / 66 | 88 / 74 / 70 | 89 / 70 / 65 |
| 4 | 58.9 / 41.1 | 88 / 71 / 67 | 86 / 69 / 66 | 88 / 69 / 65 |
| 5 | 73.6 / 26.4 | 88 / 73 / 69 | 88 / 72 / 70 | 87 / 70 / 65 |
| 6 | 88.3 / 11.7 | 88 / 72 / 66 | 89 / 73 / 70 | 88 / 74 / 68 |
| Continued SFT | 100 / 0 | 88 / 72 / 67 | — | — |

After two through six SFT epochs, the two GRPO rewards differed by at most two correct verdicts and four faithful translations. All five paired intervals for faithfulness included zero. For example, the six-epoch verdict branch had the same 88 correct verdicts as continued SFT and two extra faithful translations. One repaired a predicate spelling in ProverQA easy 10. The other repaired which animal the cat chases in ProofWriter RelNoneg-OWA-D5-584 Q19.

![Development counts and paired intervals across switch points](../../runs/clean192/s73/sweep/verdict_1e-4/rewards.png)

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

## Compute and training checks

The following pairs show gold-FOL reward first and verdict reward second. A visit samples four translations of one question. An informative batch receives two optimizer updates. We count the FLOPs of generation, policy scoring and learning, including SFT. Solver calls and evaluation are outside this model FLOP estimate.

| SFT epochs | Total FLOPs (10¹⁵) | GRPO visits | Groups with varying reward | Optimizer updates |
|---:|---:|---:|---:|---:|
| 1 | 4.8230 / 4.8020 | 216 / 207 | 73 / 65 | 20 / 18 |
| 2 | 4.8410 / 4.7961 | 282 / 303 | 37 / 28 | 24 / 20 |
| 3 | 4.8299 / 4.8103 | 228 / 252 | 27 / 22 | 20 / 20 |
| 4 | 4.8081 / 4.7945 | 180 / 195 | 19 / 13 | 16 / 12 |
| 5 | 4.7851 / 4.8018 | 117 / 126 | 11 / 8 | 10 / 10 |
| 6 | 4.8239 / 4.8439 | 51 / 60 | 6 / 5 | 6 / 6 |

The budget target was 4.8 × 10¹⁵ estimated model FLOPs. Continued SFT reached 4.8023 × 10¹⁵. Fewer groups with varying reward can free up compute for more rollouts because the implementation skips gradients for groups with zero advantage. All 192 questions appeared in SFT. The shorter GRPO stages saw a subset, including only 60 distinct questions in the six-epoch verdict run.

- **Data and settings.** The [plan](VERDICT_PLAN.md) and [saved design](../../runs/clean192/s73/sweep/verdict_1e-4/design.json) fix 64 training and 32 separate development questions each from ProverQA, ProofWriter and ProntoQA. We reused the six saved Qwen3-1.7B SFT checkpoints, seed 73, balanced order, initial GRPO rate 1e-4 with the same decay, temperature 0.8 and response limit 768 tokens. We chose the rate using the earlier [gold-FOL sweep](LR_SWEEP.md). We did not tune it independently for verdict reward.
- **Reward.** SFT saw all 192 gold translations. Verdict GRPO received the English and the source verdict for scoring. Only the English and task instructions entered the prompt. The raw solver result earned 1 for the exact source label and 0 otherwise. Invalid and inconsistent outputs earned 0. Unknown earned 1 only on an Unknown label. The [gold-FOL comparator](ALLOCATION_LR.md) used binary equivalence of each aligned premise and the query after name normalization.
- **Training audit.** We replayed all 4,572 verdict rollouts, independently checked 4,424 valid solver predictions, and verified the recorded reward counts, updates and adapter files. The two arms produced identical first-batch texts at all six switches. Offline, 642 of 4,204 verdict passes failed the ordered Z3 check. This includes potential naming differences. No gold comparison entered verdict GRPO.
- **Evaluation.** We decoded one greedy output per question with the trained adapter active. The 576 new outputs contained 209 distinct question and output pairs. Of these, 144 had identical previously reviewed pairs. I reviewed the [65 new pairs](verdict_alloc.tsv) against the English, checking changes against earlier translations. This is a single AI assessment without independent human validation. The [rubric](DIRECT.md#how-i-read-each-output) requires every premise and the query to survive. Qualified readings count separately. The ordered Z3 metric uses the same checker as gold-FOL training.
- **Uncertainty.** Each interval uses 20,000 paired bootstrap resamples of development questions within dataset. The [contrast file](../../runs/clean192/s73/sweep/verdict_1e-4/contrasts.csv) and figure subtract the reference from the verdict branch. The one-epoch discussion above reports the gold-FOL lead, reversing the sign. These intervals describe variation across questions, with no adjustment for multiple comparisons. One seed cannot measure variability across runs. All results are development results. The study measures the value of reusing rich labels in GRPO after SFT, with no change in the number of rich labels collected.

[Paired transitions](../../runs/clean192/s73/sweep/verdict_1e-4/transitions.csv) · [All 19 checkpoints and notes](../../runs/clean192/s73/sweep/verdict_1e-4/translations.csv) · [Verdict training](../../supervision/verdict_alloc.py) · [Reward replay](verdict_audit.py)

## Reproduction

From the repository root, with the previous gold-FOL study and saved SFT checkpoints in place, the following commands verify the inputs, replay the saved results and rebuild the report files. The training entry point skips completed runs. The review queue should be empty with the archived readings.

```bash
source env.sh
python -m supervision.verdict_alloc preflight
python -m supervision.verdict_alloc run
for epoch in 1 2 3 4 5 6
do
    python -m paper.faithfulness.verdict_alloc audit "$epoch"
done
python -m paper.faithfulness.verdict_alloc queue
python -m paper.faithfulness.verdict_alloc report
python -m paper.faithfulness.verdict_plot
python -m unittest supervision.test_verdict_alloc paper.faithfulness.test_verdict_alloc
```
