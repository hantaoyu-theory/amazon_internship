# How should a post-training pipeline use worked solutions and final outcomes?

[Follow-up on substituting fresh answer labels for formalizations](VERDICT_LITERATURE.md) · 29 December 2026

**Literature review · 28 December 2026**  
[Selected BibTeX entries](related_work.bib) · [Project protocol](../supervision/README.md) · [Development scores](../runs/flops/s73/comparison.md) · [Translation audit](faithfulness/PAIRED.md)

**The broad problem has direct precedents.** One open comparison is how the *use* of a given reference changes what the model learns under a fixed compute budget. Can an outcome label substitute for a worked solution on a given problem? Does the answer change when we require both a correct outcome and a faithful solution?

For each question, distinguish three objects. The **reference** is a complete FOL translation or a worked mathematical solution. The **outcome** is the source verdict or final answer. The **reward** compares the student's executed formula or proposed answer with that outcome. Giving the teacher the outcome provides different information from telling a student that its attempt passed. A trusted complete reference usually contains enough information to recover the outcome, so reusing both fields on the same question need not require two annotations.

## Closest precedents

| Prior study | What it already establishes | Remaining question |
|---|---|---|
| [Ni, Yin & Neubig, AAAI 2020, Tables 2–3](https://cdn.aaai.org/ojs/6375/6375-13-9600-1-10-20200517.pdf#page=5) | WASSP learns from execution results and actively requests full programs for a subset. WikiSQL execution accuracy rises from 75.6% with no gold programs to 78.6% at 1.8% coverage and 80.3% at full coverage. On WikiTableQuestions, the benefit depends strongly on the initial parser. | How does the *way we use* those same gold labels affect fidelity and learning per FLOP in LLMs? A label-fraction sweep alone would repeat a familiar question. |
| [ReFT, ACL 2024, Fig. 1](https://aclanthology.org/2024.acl-long.410/) | On GSM8K, MathQA and SVAMP, supervised learning from worked solutions followed by PPO using answer rewards on the same questions improves over SFT. | What happens when continued SFT receives an equivalent total model FLOP budget, and when we can use the reference through a teacher? |
| [Wang et al., EMNLP 2026](https://aclanthology.org/2026.emnlp-main.2450/) | They study how to divide a fixed annotation budget between SFT and DPO or GRPO, including different annotation costs. Multiple allocations perform near the best. [Their cost model](https://arxiv.org/html/2609.01573) prioritizes annotated samples. | With the questions and their labels already in hand, how should each label be reused? Annotation coverage and training FLOPs can vary independently. |
| [Hossain et al., OASIS, Tables 2 and 4](https://arxiv.org/pdf/2609.37915#page=8) | The closest math comparison. They evaluate SFT on solutions, GRPO on final answers, self-distillation with a solution, and self-distillation using only answer labels to select student trajectories. In a separate [cost comparison](https://arxiv.org/pdf/2609.37915#page=9), the 4B student scores 63.70 versus 63.60 Avg@12, with 51,200 versus 12,800 rollouts and 6,400 versus 12,800 problems seen. | Can outcome-only training substitute for solutions with the same question IDs and model FLOPs? The reported scores use different amounts of data and generation. |
| [Zhang et al., AMPLE-Math, §3.1](https://arxiv.org/pdf/2609.20612#page=4) | They construct six views of 5,319 math problems from final answer to full reasoning trace, plus a teacher receiving neither. For Qwen3-1.7B at step 100, the incremental gains for answer and full trace are both about 0.6 points with intervals spanning zero. | Measure how much the label adds *beyond access to the teacher*. Their experiment uses a frozen copy of the model with different reasoning modes. Our teacher is larger than the student. |
| [Tian et al., Table 1](https://arxiv.org/pdf/2609.25623#page=6) | Under self-distillation, answer-only and complete-solution teacher contexts score within 0.2 points at 4B and 8B. At 1.7B the complete solution leads by 1.76 points. These are primary-run means of separately selected benchmark peaks. | Does that ranking transfer to fixed-budget training and solution quality? Comparing teacher contexts alone is already well covered. |
| [Q. Yu et al., §6 and Fig. 6](https://arxiv.org/pdf/2604.22074#page=7) | They vary the number of expert reasoning traces for SFT before outcome RL across 2, 8, 64 and 512. They measure the sufficiency and causal importance of reasoning separately from final accuracy on ReasoningGym tasks. | Can we identify which reference uses repair specific translation errors invisible to a verdict? An SFT size sweep plus an extra quality metric has precedent. |

The WikiSQL figures use different selection rules. [Table 4](https://cdn.aaai.org/ojs/6375/6375-13-9600-1-10-20200517.pdf#page=6) holds the number of gold programs at 1,000 (1.8%). Random selection reaches 76.4% execution accuracy, targeting failures reaches 78.6%, and selecting the most uncertain failures reaches 79.0%. The abstract reports the strongest rule. Table 2 uses failure-based selection throughout. Allocation across questions can matter as much as a substantial increase in the number of labels.

## What can a worked solution add?

- **Entry into the task.** [Misra et al., Fig. 6](https://arxiv.org/pdf/2611.26756#page=6) show that for OLMo-2-1B on GSM8K, as few as eight short synthetic examples of the expected format before GRPO can outperform full GSM8K SFT followed by GRPO in answer accuracy. The size and content of the supervised warm-up both change. This motivates a format control in FOL, and leaves open how much semantic supervision is needed.
- **Information about errors hidden by the answer.** In [Uesato et al., Table 1](https://arxiv.org/html/2211.14275), few-shot plus final-answer RL and SFT on worked solutions have similar GSM8K final-answer error under majority voting (23.5% and 22.3%). Among correct answers, the estimated trace error rates are 19.8% and 11.4%, with wide, overlapping intervals. Evaluate both outcome accuracy and solution quality, and distinguish a demonstrated solution from labels on each step of a student's attempt.
- **Feedback throughout training.** [Damani et al., §3.5.1](https://arxiv.org/html/2607.01181) use a discriminator trained on human demonstrations alongside verifiable rewards. In Countdown-Code with an intentionally flawed verifier, this reduces gaming relative to SFT followed by RL with KL regularization. Their result motivates testing whether references help as ongoing feedback on new attempts even after a model knows the format. A failed unit test and a mistranslated premise are different errors, so the transfer to FOL requires an experiment.

## Direct work on formalization

- [Lee et al., ACL 2025, Fig. 3](https://aclanthology.org/2025.acl-long.286/) use entailment labels as verifiable rewards for NL-to-FOL translation. A solver scores combinations of candidate translations, and the model learns a sentence-level ranking. This directly anticipates verdict supervision.
- [LogicLLaMA, §4.2.3](https://arxiv.org/html/2305.15541) uses PPO with a reward combining logical equivalence to a reference and lexical similarity. [LogicPO](https://arxiv.org/html/2506.18383) trains whole-problem translators with SFT and preference optimization. A reference can already serve as a target or as a way to score candidates.
- [Singh et al., Table 3](https://arxiv.org/pdf/2609.11085#page=6) train a verifier using reference equivalence. They evaluate synthetic wrong encodings that preserve the verdict on ProverQA, ProofWriter and ProntoQA, among other datasets. Our natural student errors and direct English review answer a different question. Reference equivalence depends on reference quality.
- [Our earlier paper, §§4–5](https://arxiv.org/html/2609.32201) varies teacher context on the same three benchmarks. Gold FOL is the autoformalization privilege. The earlier verdict privilege is used for direct question answering. The new project asks how to use these resources to train a translator across methods.

## What the current results can tell us

The [five original runs at 768 questions](../runs/flops/s73/summary.json) share the same training IDs and each spends about 19.2 × 10¹⁵ estimated model FLOPs. These are **development results, one seed**. The valid column counts solver outputs of True, False or Unknown. Invalid outputs and inconsistent theories fail. The [English review](faithfulness/PAIRED.md) covers the three methods initialized by SFT.

| Method | Usable solver output / 96 | Correct outcome / 96 | Fully faithful / 96 |
|---|---:|---:|---:|
| GRPO from base | 24 | 9 | Unreviewed |
| Verdict-conditioned OPD from base | 28 | 13 | Unreviewed |
| Continued SFT | 95 | 91 | 75 |
| SFT → GRPO | 94 | 89 | 75 |
| SFT → verdict-conditioned OPD | 91 | 88 | 74 |

Two different obstacles are visible. With only verdicts, the model often fails to produce an executable, consistent theory. With references, correct outcomes can still conceal translation errors. In the original continued SFT run, 6 of 91 correct verdicts contained definite translation errors. The remaining gap includes ambiguous or qualified cases. The endpoint differences in faithfulness across the three SFT arms are too small to rank them reliably.

### What answer rewards miss in the saved GRPO groups

I counted groups by logged step and question ID after the shared SFT start. Every group contains four sampled translations. The last column counts **a subset of the all-correct groups** where at least one translation matched the gold formula's ordered syntax trees up to consistent renaming and at least one did not. These are training visits, so a question can contribute more than once.

| Training questions and run | Groups | All four correct | Mixed | All four wrong | All correct, split on structural match |
|---|---:|---:|---:|---:|---:|
| 192 original | 231 | 202 | 25 | 4 | 19 |
| 192 repeat | 240 | 209 | 25 | 6 | 10 |
| 768 original | 1,029 | 961 | 62 | 6 | 80 |
| 768 repeat | 999 | 930 | 64 | 5 | 88 |

At 768 in the repeat, 85 of the 88 groups came from ProverQA, two from ProofWriter and one from ProntoQA. Binary group-relative rewards gave all 88 groups zero advantage. A reference could distinguish some of these translations, but treating all structural differences as mistakes would penalize valid alternatives. These two training examples illustrate why.

- **ProverQA easy 128, logged step 12.** The text says an experienced Madisyn is either disciplined or adventurous, exclusively. She is experienced and not disciplined. One translation inserted an extra negation on disciplined inside the rule. All four queries about dedication returned the correct Unknown. Replacing only the query with “Is Madisyn adventurous?” gave True for the reference and three samples, False for the altered sample. The extra query is a post hoc diagnostic.
- **ProverQA easy 88, logged step 17.** One sample reversed the order of two disjuncts and used a consistent alternative predicate name. This changed the structural score while preserving the meaning.

[Reproduce the counts and both examples](rollout_ties.py) with `source env.sh` and `python -m paper.rollout_ties` in the project root. The original and repeat use the same seed. These counts do not estimate the number of semantic errors or the gain from changing the reward.

## The experiment I would prioritize

**When does seeing the full solution help a model distinguish a valid approach from a lucky answer?**

Start with the case where both fields already exist. Use the same 768 questions, the same three-epoch supervised start, and the same total estimated model FLOPs. Charge the shared start, rollout generation, teacher inference, and updates. This estimates the value of **reusing** the reference after SFT. Showing the teacher a longer solution or inducing more GRPO updates can reduce the number of visits that fit in the budget. Report those counts and include a secondary comparison at equal visits to distinguish information gains from changes in exposure.

| Comparison | What changes | What we learn |
|---|---|---|
| OPD without a label vs OPD with the verdict vs OPD with the reference and verdict | Only the frozen teacher's input. All three students see the same kind of question. | The first difference measures what the answer adds to teacher access. The second measures the extra value of showing the solution. |
| GRPO with outcome reward vs GRPO with reference-based checks | Use the reference to distinguish candidates that tie on the verdict. Hold the sampling and update rules fixed. | Whether extra distinctions change the gradient and improve *held-out* translation quality. |
| Continued SFT vs the strongest of those uses | The same gold reference becomes either a direct target, teacher context, or a source of feedback. | How to spend compute once a worked solution is available. Select the comparison on development data and report all arms. |

Rescore the saved groups with a semantic check. Separate all-wrong, mixed and all-correct verdict groups. Measure how often a reference check breaks a tie, how often it detects a genuine error on blinded review, and how many formerly uniform groups would gain nonzero advantage. Report the rate both per group and per training FLOP. This offline analysis can rule out a weak proposal but cannot estimate its effect after policy updates.

For FOL, validate the candidate and align symbols before comparing individual premises and the query under the dataset’s logic. Another test is to ask independent questions about the generated premises, excluding the original question and its negation. Keep additional evaluation questions held out. Check that the proposed reward accepts alternative correct translations. A literal string match is unsuitable. The [data audit](../supervision/README.md) documents both reference repairs and the ProofWriter semantics.

With **verdicts alone**, start from the base model. Compare outcome GRPO, OPD with the question alone, and OPD with the answer given to the teacher. Include a common grammar-constrained decoding control to test how much of the gap comes from format validity. Use no gold translations to tune, select examples or construct rewards in this setting.

For a second experiment, give all 768 questions their verdict and reveal the full translation for nested subsets, for example 0, 24, 96, 192 and 768 questions, balanced across domains. Use the same subset for every recipe at each level. Compare spending the available references up front in SFT with using them during GRPO or OPD. Preserve coverage of all question IDs through the outcome stage. An SFT-only baseline that sees fewer questions should be labeled separately. Report the smallest reference count that attains a predeclared outcome *and* quality target, with uncertainty over seeds and questions.

A separate allocation test could ask **which examples deserve a full solution?** From a common small supervised start, compare random allocation, prioritizing frequent failures, and prioritizing problems whose sampled solutions give the right answer but disagree on independently checkable claims. Rank candidates without viewing unrevealed references. Fix the number of additional references, the way they are used, the question pool, the domain balance and the compute, including scouting rollouts. Solve this first on ProverQA, where most of the observed variation lies. The other two domains test whether the distinction still matters at high verdict accuracy.

For math, map the reference to a worked solution and the outcome to a final answer. Start with a subset where intermediate claims can be checked independently, such as arithmetic word problems with verifiable equations. The student must supply the intermediate reasoning. Judge alternative derivations on their own merits, without requiring identical steps. Answer correctness, mathematical validity and whether a model relied on a particular explanation are distinct properties. Report human or model costs for any new checks. A reference alone does not supply step-level correctness labels for arbitrary attempts.

## Other findings that narrow the claim

- **How to combine supervision.** [Prefix-RFT](https://arxiv.org/abs/2507.01679) uses demonstrations to start rollouts. [APEX](https://arxiv.org/abs/2612.19853) uses model likelihoods to balance SFT and GRPO. [MO3](https://arxiv.org/abs/2612.20453) triggers an expert update on the same problem using the count of correct rollouts in a small pilot. [PRISM](https://arxiv.org/abs/2601.07224) assigns agent training data to SFT or RL using gradient concentration. A rule that simply sends unsolved questions to SFT needs strong controls.
- **What a verifier rewards.** [Pasupat & Liang](https://arxiv.org/abs/1606.06900) filter spurious logical forms using answers in alternative worlds. [Rai et al.](https://arxiv.org/abs/2611.34363) find counterfactual SQL execution detects more incorrect programs, yet their stronger training reward rarely changes feedback and produces no in-domain gain. This motivates measuring reward disagreement before training.
- **What a worked solution means.** [Uesato et al.](https://arxiv.org/abs/2211.14275) distinguish answer errors from reasoning errors in GSM8K. [Lightman et al.](https://arxiv.org/abs/2305.20050) study explicit step-level feedback for math reward models. Step labels on candidate solutions are an extra supervision source. Counting them as free would distort the comparison.
- **Compute controls.** [Liu et al., §3](https://arxiv.org/pdf/2611.08453#page=3) compare OPD and GRPO under measured token counts and estimated FLOPs on math and code, charging for the teacher. Our [estimator](../supervision/flops.py) adapts the stage accounting in [Shen et al., Appendix D](https://arxiv.org/pdf/2607.16097#page=19). Keep the number of questions, number of reference annotations, and training compute as separate quantities. The existing 192 versus 768 comparison changes all three in the supervised runs.

## Scope

Targeted search of arXiv titles, abstracts and full text, ACL Anthology, AAAI proceedings, OpenReview and the cited papers' related work. Search families included weakly supervised semantic parsing, denotations and spurious programs, entailment-preserving NL-to-FOL translation, annotation allocation, answer-only and worked-solution supervision, demonstration-guided RL, privileged context distillation, and matched training FLOPs. The links include conference papers and preprints. No single paper located combines the full proposed comparison across formalization and math. A broader search could uncover further overlap.
