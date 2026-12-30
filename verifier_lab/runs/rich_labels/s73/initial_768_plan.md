# How much rich supervision do we need, how should we use it, and where?

Research plan, 28 December 2026 · [Literature review](related_work.md) · [Earlier controls](../supervision/README.md) · [Development results](../runs/rich_labels/s73/summary.md)

For each question we can observe an outcome and, optionally, a worked solution. The outcome is a source verdict in autoformalization or a final answer in math. The rich label is a reference translation or a worked solution. The solver checks a proposed translation against the source verdict. A proposed derivation in math can reach the right answer through faulty reasoning. Count the number of questions with a full solution once, irrespective of how many times a method uses it.

**The central measurement is the value of a worked solution at a fixed number of questions and a fixed training budget.** We want to know whether changing how or where we use solutions can reduce the number needed for a given performance level. No student behavior categories or expected ranking enter the design.

## 1. How much?

Freeze the 768 seed-73 training questions from the existing FLOP comparison, one per context and 256 each from ProverQA, ProofWriter and ProntoQA. Keep all 768 source verdicts available. Reveal nested subsets of reference translations chosen by the original randomized ordering within each dataset.

| Gold translations | Per dataset | Coverage | Initial training | Continuations |
|---:|---:|---:|---|---|
| 0 | 0 | 0% | Base model | GRPO or verdict-conditioned OPD |
| 24 | 8 | 3.125% | Three SFT passes | Same two methods |
| 96 | 32 | 12.5% | Three SFT passes | Same two methods |
| 192 | 64 | 25% | Three SFT passes | Same two methods |
| 768 | 256 | 100% | Three SFT passes | Same two methods, plus continued SFT |

The 0 and 768 endpoints come from the five original full-pool runs. For 192 reuse only the saved three-pass SFT prefix. The earlier 192-question endpoints cover too few questions and use one quarter of the compute. At every interior level the continuation sees the entire pool, including all questions used in SFT, with only verdict labels. Keep full-pool SFT as the benchmark. A partial-label SFT-only model would see fewer training questions.

Every recipe pays for the initial SFT passes, all training rollouts, teacher calls and updates within **19.2 × 10¹⁵ estimated model FLOPs**, with the existing ±5% tolerance. Retain runs outside that range for diagnostics and exclude them from matched comparisons. Preserve the original minibatch sizes, learning rates, optimizer, decoder and endpoint scoring. Report exposure counts because fewer SFT passes in aggregate leave more compute for outcome training. This estimates the performance of the complete recipe. A separate control with equal supervised token exposure would isolate the effect of adding distinct solutions from the effect of doing more SFT.

Compare paired gains from each increase in coverage within each method. Report gains per additional reference and per reference token. A coverage level can match full-label outcome accuracy while losing semantic fidelity. Report both outcomes separately. Use fixed-budget endpoints for primary comparisons.

## 2. How?

At the same coverage, give every method the **same gold IDs** and verdicts. Keep the standard methods. Measure two different effects.

1. **First use.** Compare an initial SFT pass on the revealed labels followed by outcome training against spending the same total compute using the labels during training. For OPD, give the teacher the verdict on all questions and add the reference only where revealed. For GRPO, use the verdict everywhere and add validated semantic checks only on revealed questions. Include a common minimal format control if cold-start generations rarely execute. Count any examples used by this control.
2. **Reuse after SFT.** From a shared three-pass prefix, compare the current verdict-only continuation with the same continuation given access to those same references. In OPD also remove the verdict from the teacher context in a control to measure the contribution of the label beyond teacher access. Charge longer teacher prompts and any extra updates. Include continued SFT when every question has a reference.

Check a prospective reward offline for false rejections of equivalent translations and for how often it changes the relative ordering of actual rollouts. Structural match and literal reference likelihood are diagnostics. Neither certifies faithfulness. A reference is one valid solution, and a reference-based reward must allow alternatives.

## 3. Where?

With the number of rich labels and their use fixed, vary **which questions** receive them. Use the same pool and domain quotas. Compare uniform random selection, broad coverage of input types, frequent student failures and disagreement among student solutions that yield the same correct outcome. Use only the question, outcome and student attempts when selecting. Withheld solutions cannot influence selection.

Use a common scouting model and exactly the same bank of attempts for all selection policies. Any gold seed belongs in every method's label count. Charge scouting to every paired policy, then compare to a separate random baseline that spends the scouting compute on training. Prespecify ranking, tie-breaking and fallback when a stratum is small. The historical rollouts of a student trained on all gold labels are useful for diagnostics only.

## What would change the conclusion?

The strongest result would be a measurable interaction. For example, a policy for choosing which solutions to reveal might save labels under imitation but have little value when they serve as feedback. Measure that interaction by crossing at least two uses and two selection policies at two interior budgets. Include random selection in every comparison. Similar results across policies would also be informative if confidence intervals exclude practically meaningful differences.

The first sweep is exploratory. Use 32 held-out development questions per dataset, the original greedy evaluator and a separate review against the English. Report solver usability, verdict accuracy, faithful translations and definite translation errors among correct outcomes. Break down results by dataset. Review outputs without method names, keep qualified cases separate and disclose review provenance. Replicate with independent training and subset seeds before claiming a general effect. Keep the 900 test IDs reserved until recipes and decision thresholds are fixed.

For math, use a fixed question bank with verified answers and selectively reveal worked solutions. Separate final-answer accuracy from validity of the derivation and account for any new verification labels. Begin with independently checkable intermediate calculations. Ask which conclusions from autoformalization transfer, allowing either direction of change.
