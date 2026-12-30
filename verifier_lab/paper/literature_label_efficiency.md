# How many cheaper labels recover the performance of richer supervision?

Independent review, 29 December 2026 · [Formalization and parsing](literature_logic.md) · [Reasoning and post-training](literature_reasoning.md)

**The clearest precedent outside semantic parsing is document extraction.** Zhou et al. compare a small fully annotated start plus increasing amounts of binary feedback with full annotation of the remaining pool. Earlier work on rationales also estimates how many label-only examples reach the same score as examples with explanations. None of these ratios directly predicts how many new verdicts will recover both solver accuracy and faithful English-to-FOL translation.

## A direct comparison with a fully supervised target

[Zhou et al., EMNLP 2023, §5.1 and Fig. 4](https://aclanthology.org/2023.emnlp-main.233.pdf#page=6) start with 100 fully annotated documents. For Supply Chain, the full comparison adds 10,000 fully annotated documents. The alternative reveals simulated yes/no judgments on actively selected candidate spans from that pool and retrains with the initial data. [Appendix A.5, Table 5](https://aclanthology.org/2023.emnlp-main.233.pdf#page=13) reports the following results.

| Supply Chain | Initial | Selective 10% | Selective 20% | Selective 30% | Full |
|---|---:|---:|---:|---:|---:|
| Average end-to-end maximum F1 | .547 | .687 | .704 | .706 | .705 |
| Fraction of initial gap closed | 0% | 88.6% | 99.4% | 100.6% | 100% |

At 20% of estimated annotation cost the score still falls .001 short. At 30% it exceeds the reference by .001. Both differences are descriptive. [Figure 6](https://aclanthology.org/2023.emnlp-main.233.pdf#page=7) also varies initial supervision over 50, 100 and 250 documents. Each binary judgment directly assesses a candidate field. In FOL, one stored verdict permits repeated scoring of translations and can reward an incorrect premise.

## What changes the apparent substitution rate?

| Study | Quantity varied and result | Implication |
|---|---|---|
| [Zaidan, Eisner & Piatko, NAACL 2007, §6.2 and Fig. 3](https://aclanthology.org/N07-1033.pdf#page=6) | They hold the number of reviews with human rationales fixed and add class-only reviews. At 800 total reviews, 0, 400 and 800 with rationales give 86.9%, 89.2% and 89.3% accuracy. | The two-dimensional grid permits both adding new prompts and enriching existing ones. Only classification is assessed. |
| [Sharma & Bilgic, Machine Learning 2018, Table 3](https://link.springer.com/content/pdf/10.1007/s10994-017-5671-3.pdf#page=11) | On IMDb, naïve Bayes with binary features reaches .75 AUC with 102 label-only reviews or 22 with simulated one-word rationales. At .85 the counts are 339 and 257. | Even for one classifier the ratio changes from 4.6 to 1.3. These compare two separate curves. |
| [Wang, Sharma & Bilgic, Findings of ACL 2022, §§4–5 and Table 1](https://aclanthology.org/2022.findings-acl.161.pdf#page=7) | For 80% IMDb accuracy, they report 73 documents for label-only BERT, 63 for one rationale method and 23 for another. Label-only BERT never reaches 90% through 310 documents. | The training objective matters. Counts such as 23 are curve estimates because the experiment begins with 10 documents and adds 20 per step. |
| [Shu et al., SIGIR 2020, §3.3 and Table 7](https://www.microsoft.com/en-us/research/wp-content/uploads/2020/05/SIGIR_2020_Learning_with_Weak_Supervision_from_User_Interactions.pdf#page=8) | Hydra starts on clean examples, then gradually incorporates weak ones. Holding 1,800 clean request-for-information emails fixed, adding 0, 3,240 or 16,200 distinct weak examples yields 68.8%, 71.1% or 80.4% accuracy. | The labels differ in reliability. A verdict can be perfectly reliable and still reveal little about an individual formula. |
| [Narang et al., WT5, 2020, §4.5 and Fig. 3](https://arxiv.org/pdf/2004.14546#page=7) | WT5 retains all task labels and removes explanation targets. On e-SNLI, accuracy stays roughly flat while explanation BLEU falls as supervision declines to 100 explanations. | Compare both outputs against the same reference. BLEU measures overlap. FOL faithfulness requires checking meaning independently. |

**A crossover can depend on the benchmark.** [Zhu et al., ACL 2023](https://aclanthology.org/2023.acl-long.796.pdf) show how much clean validation labels can contribute if used for training. [Zhang et al., NeurIPS 2024, §4.1](https://papers.neurips.cc/paper_files/paper/2024/file/dd26d03d50af993ed052578c730e9729-Paper-Datasets_and_Benchmarks_Track.pdf#page=6) vary the clean label count. Supervised training catches up with weak supervision followed by clean fine-tuning below 200 clean labels on four of six earlier tasks. Amazon31 and Banking77 show no crossing through 1,000. Disclose rich development labels used for model selection separately from training labels.

**Training access takes different forms.** In [Lopez-Paz et al., ICLR 2016, Fig. 2](https://arxiv.org/pdf/1511.03643#page=8), a teacher sees clean CIFAR-10 images while the student sees noisy versions. Distilling on the 300 labeled examples alone fails to improve the student. Extending soft predictions to all 50,000 images helps. Here, the student must itself generate the rich output at inference. [Robinson et al., ICML 2020, §4.2](https://proceedings.mlr.press/v119/robinson20a/robinson20a.pdf#page=7) likewise evaluate a fine target on TREC with six coarse classes and 50 fine ones. Their weak pretraining precedes strong fine-tuning, reversing the proposed order.

## From a crossing to a cost claim

**Prices are separate inputs.** [Mallen & Belrose, 2024, Fig. 1](https://arxiv.org/pdf/2410.13215#page=2) assume ten weak labels cost one clean label. Their five-task aggregate favors mixed supervision at budgets equivalent to 256–512 clean labels. [Matsuo et al., CVPR 2025, §6.3 and Fig. 4](https://arxiv.org/pdf/2503.06517#page=7) actively select both examples and annotation granularity. On CIFAR-100, reducing the assumed superclass label cost from half to one eighth of an exact label shifts the best fixed mixture from 40% to 80% weak supervision. For a measured comparison, [Kreutzer et al., EAMT 2020, §3.4 and Fig. 3](https://aclanthology.org/2020.eamt-1.15.pdf#page=3) find that correcting a translation takes 42 seconds longer on average than marking errors.

For a start with \(g\) gold translations, take the smallest tested verdict count \(v\) for which **one model** reaches both reference scores. Report the separate crossings too. A crossing at zero means the start already qualifies. If no point qualifies, give the largest tested budget and both remaining gaps.

The ratio \(v/(128-g)\) averages over 96 or 64 forgone translations. Under constant per-example annotation costs, the mixture saves annotation expense exactly when \(c_{\rm gold}/c_{\rm verdict} > v/(128-g)\). The [one-pass design](../supervision/verdict_curve.py) also increases rollout work with \(v\) and changes the learning-rate schedule. A crossing estimates what this training recipe achieves. It cannot isolate the effect of more labels at fixed compute.

**Freshness is relative to the starting model.** Comparing the [verdict order](../runs/verdict_curve/s73/design.json) with the [SFT IDs](../runs/fixed_sft/s73/design.json), neither start shares prompts with the verdict pool. Prefixes of 16, 64, 256 and 1,024 contain 0, 1, 3 and 18 prompts respectively from the additional examples seen by the 128-example comparator. Those prompts supply only verdicts to GRPO.

## Evidence for matching a reference

1. **Keep the target fixed.** The [ProverQA development curves](faithfulness/PROVER_CURVE.md) give 118 correct verdicts and 59 faithful translations at the 128-example model’s step 44. Its peak faithfulness of 63 occurs at another checkpoint. The 32-example start already has 58 faithful translations. A one-question gain closes that entire gap. Report paired differences, and distinguish matching both rates from getting both properties on the same items.
2. **Separate exploration from confirmation.** Choosing a checkpoint or budget on development data and evaluating it there introduces [selection bias](https://jmlr.org/papers/volume11/cawley10a/cawley10a.pdf). Freeze the models and acceptable shortfalls before confirmation on independent data. Pair contexts across methods and resample training replicates separately when available, following [Sellam et al., ICLR 2022, §3.2](https://arxiv.org/pdf/2106.16163#page=6). One seed supports uncertainty over contexts alone.
3. **Account for all opportunities to claim success.** For a fixed comparison, take the larger of two valid one-sided noninferiority p-values to require both endpoints. If searching multiple comparisons for any success, control familywise error across those comparisons, for example with Bonferroni. [Angelopoulos et al., Learn then Test, Propositions 2 and 6](https://arxiv.org/pdf/2110.01052#page=6) give the testing logic. A confirmed feasible budget supplies an upper bound on the minimum. Establishing a minimum also requires ruling out every smaller tested budget.
