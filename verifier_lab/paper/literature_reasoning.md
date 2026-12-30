# How many answer labels can replace additional worked solutions?

Independent literature review, 29 December 2026. The search covered LLM post-training, mathematical reasoning, weakly supervised equation generation, and solver-based formalization. I checked quantitative claims against primary papers, including appendices and relevant figure panels. Values marked ≈ are visual estimates. The studies below use different tasks, model priors, reward functions, and units of data.

## Bottom line

There are direct precedents for allocating a budget between SFT and GRPO, measuring recovery against a fully supervised target, and testing whether reasoning quality survives that recovery. **The papers reviewed do not supply a defensible numerical answer for the 32- or 64-to-128 experiment.** The closest comparisons vary different quantities.

| Study | What varies | What the comparison establishes |
|---|---|---|
| [J. Wang et al., Fig. 9](https://arxiv.org/pdf/2609.01573v1#page=18) | Total annotations and SFT share, including SFT alone | A grid of sequential SFT and binary GRPO runs on GSM8K. Some grid points share a nominal SFT count. |
| [Anugraha et al., Table 28](https://arxiv.org/pdf/2510.01146v2#page=49) | 50k rich examples plus 50k verdicts versus 100k rich examples | One equal-count replacement test. The GRPO branch falls short on the reported average. |
| [Tsilivis et al., Fig. 5](https://arxiv.org/pdf/2510.11495v2#page=11) | Trace availability during SFT and subsequent GRPO training duration | A partially supervised model overtakes the best full-trace SFT reference. The horizontal axis counts generated sequences. |
| [Yu et al., Fig. 4](https://arxiv.org/pdf/2512.12690v1#page=6) | 1k–20k GRPO samples against a fixed 2k SFT line | An explicit comparison of training set sizes needed for comparable performance in separate post-training runs. |
| [Yan et al., Table 2 and Fig. 2](https://arxiv.org/pdf/2605.15012v1#page=6) | 64–512 demonstrations alongside a large answer-only pool | A few demonstrations can improve GRPO when reused throughout training. |

## The closest measurements

**Joint data allocation.** Jingtan Wang et al. (2026) sweep total budget \(B\) and SFT fraction \(r\in\{0,.25,.5,.75,1\}\), train on \(\lceil rB\rceil\) SFT rows, then use \(\lfloor(1-r)B\rfloor\) rows in the second stage. Their main analysis concerns near-optimal fractions across model sizes for \(B\ge5{,}000\). The plots extend down to 100. The GSM8K experiment uses one GRPO epoch with four generations per prompt. See [§3.1 and Table 5](https://arxiv.org/html/2609.01573v1) and the [binary final-answer reward in the released implementation](https://github.com/JTWang2000/Scaling-SFT-RL/blob/main/tuning/training/rlvr_training.py#L181-L184).

The [Llama-8B math panel in Appendix B, Fig. 9](https://arxiv.org/pdf/2609.01573v1#page=18) permits a comparison across budgets. At \(B=5{,}000,r=.5\) and \(B=10{,}000,r=.25\), the nominal SFT count is 2,500 in both cases. I read ≈50% accuracy with 2,500 GRPO rows and ≈52% with 7,500 GRPO rows. SFT alone on 5,000 rows gives ≈56%. The authors do not estimate a recovery threshold. The [SFT preprocessing](https://github.com/JTWang2000/Scaling-SFT-RL/blob/main/tuning/data/gsm8k_sft.py#L25-L49) emits a row per correct response, and [GRPO preprocessing](https://github.com/JTWang2000/Scaling-SFT-RL/blob/main/tuning/data/gsm8k_rlvr.py) uses a preference-derived pool. The counts do not establish distinct questions disjoint across stages. The heterogeneous annotation-cost sweep in Fig. 10 uses DPO.

**Replacing half the demonstrations.** In multilingual reward modeling, Anugraha et al. (ICLR 2026) train Qwen3-4B on explanations and judgments, then use the remaining 50k examples for GRPO with \(+1/-1\) for judgment correctness. [Appendix H.5](https://arxiv.org/pdf/2510.01146v2#page=38) and [Table 28](https://arxiv.org/pdf/2510.01146v2#page=49) report the following means. The authors selected the best RL checkpoint.

| Training | Seven-benchmark average | MGSM column |
|---|---:|---:|
| 50k SFT | 80.56 | 88.23 |
| 50k SFT + 50k GRPO | 80.43 | 90.17 |
| 100k SFT | 82.09 | 91.20 |

The MGSM gap narrows by 1.94 of 2.97 points, leaving 1.03 points. The overall average declines slightly. This is a close analogue of comparing 64 + 64 with 128 in a judgment task. No larger GRPO budgets are tested in this ablation.

**Recovering a full-trace baseline.** Tsilivis et al. (2025) split GSM8K training questions equally between SFT and RL. SFT already includes both worked solutions and answer-only targets. In [§5.2, Fig. 5](https://arxiv.org/pdf/2510.11495v2#page=11), Llama 3.2 3B at \(p_{\rm cot}=.05\) overtakes the ≈27% full-CoT SFT reference early in GRPO and eventually reaches ≈65% accuracy. [Appendix B.3](https://arxiv.org/pdf/2510.11495v2#page=21) describes graded rewards for tags, answer presence, and correct placement. The plot counts repeated training sequences including 32 generations per RL prompt. [Fig. 27](https://arxiv.org/pdf/2510.11495v2#page=40) shows sensitivity to the starting checkpoint at low trace availability. The prose on dropping traces reverses the convention used for the full-CoT baseline in the figures, so the plot label should not be converted into an exact count of rich labels.

**Matching separate training runs.** Yu et al. (2025) plot GRPO and a 2k-example SFT reference on MathVision, MathVerse, and WeMath. The authors describe 20k GRPO examples as broadly comparable. [Figs. 3–4](https://arxiv.org/pdf/2512.12690v1#page=6) show substantial variation. Qwen2.5-VL-7B reaches the WeMath reference by 10k, while Qwen2-VL-7B stays below its WeMath reference at 20k. These curves start from the base models. [Eq. 6 and Table 1](https://arxiv.org/pdf/2512.12690v1#page=4) specify a 90% correctness plus 10% format reward and separately compare sequential training at one scale. The result does not establish a general ten-to-one conversion.

**Few rich examples.** Yan et al. (2026) reserve 128 random expert solutions from OpenR1-Math-46K-8192 for FEST, using the remaining problems for answer verification. On Qwen2.5-Math-1.5B after 600 steps, the six-benchmark mean Avg@8 is 42.36 for FEST-GRPO, 39.79 for ordinary RL and 40.55 for RL that also trains on the reserved prompts. [Table 2 and Fig. 2](https://arxiv.org/pdf/2605.15012v1#page=6) vary the rich side through 64, 128, 256 and 512 demonstrations. The intervention repeatedly uses expert traces during RL. A fixed SFT checkpoint would isolate how much additional supervision comes from verdicts alone.

## What else can explain apparent sample efficiency?

| Comparison | Quantitative evidence | Implication for this design |
|---|---|---|
| Small warm starts | [Misra et al. (2026), §§4.6–5.5 and Fig. 6](https://arxiv.org/pdf/2611.26756v3#page=5) vary 8, 16, 32, 64, 128 and 256 synthetic three-line arithmetic examples before full GSM8K GRPO. OLMo-2-1B test pass@2 is 69.30% after eight corrupted examples, 60.71% after gold GSM8K SFT and GRPO, and 35.00% with GRPO alone. | Their small examples teach output structure. A format-only control would help separate this effect from learning FOL semantics. |
| Fresh questions | [Su et al. (2026), §3.4 and Table 3](https://arxiv.org/pdf/2604.13515v1#page=9) use 20k Lean pairs for SFT, then ≈16k GRPO prompts. Gaokao-Formal semantic pass@1 is 41.0% for SFT, then 40.6%, 48.6%, 51.4% at 100%, 30%, 0% overlap. | This directly studies novelty of prompts at fixed RL volume. Their continuous judge uses a reference Lean statement, so fresh prompts still require rich annotations. |
| Repetition | [Havrilla et al. (2024), Table 4](https://arxiv.org/pdf/2403.04642v1#page=10) show GSM8K greedy accuracy of 36% and 41% for two and four SFT epochs, then 43% and 44% after PPO. [Luong et al. (2024), Table 2 and Fig. 5](https://arxiv.org/pdf/2401.08967v3#page=6) report 58.83% SFT versus 68.91% ReFT on Galactica-6.7B GSM8K program solutions, varying warm-up epochs in the ablation. | Extra optimization on existing problems can overcome a weaker starting score. Record optimizer steps, generations, and unique questions separately. |
| One-shot outcome RL | [Y. Wang et al. (2025), Tables 8–9](https://arxiv.org/pdf/2504.20571v3#page=21) report six-task averages of 35.7 with one selected prompt and 35.9 with 1,209 prompts on Qwen2.5-Math-1.5B. Their best-average checkpoints are at steps 2,000 and 1,560 respectively. | The comparison uses binary GRPO on both sides. Selection and repeated exposure affect the result. |
| Prior skill and filtering | [Rahman et al. (2026), Table 1](https://arxiv.org/pdf/2604.18574v1#page=4) find MATH-500 Avg@16 gains of 29.7 and 10.8 points at training reward saturation after 302 and 55 steps for Qwen2.5-Math-1.5B and Llama3.2-3B-Instruct respectively, each using eight math prompts. [Appendix B.2](https://arxiv.org/pdf/2604.18574v1#page=16) filters for 1–15 successes in 16 attempts. [Fig. 6](https://arxiv.org/pdf/2604.18574v1#page=8) separately varies trace supervision on 43.5k SFT prompts. | Count labels needed for selection if filtering requires checking a larger pool. |
| Composition | [Bauer et al. (2026), Tables 1–2](https://arxiv.org/pdf/2604.18381v1#page=9) obtain 44.2% counting accuracy with 100 mixed-difficulty examples and with 500 easy examples after 300 steps. The mixed 500-example run scores 35.5%. | More labels need not give a monotone curve under fixed updates. |
| Matching training volume | [Hou et al. (2026), Fig. 6](https://arxiv.org/pdf/2611.14912v2#page=5) and [Appendix B.3](https://arxiv.org/pdf/2611.14912v2#page=20) vary SFT supervision to match GRPO’s successful or total rollouts on DAPO. Matching all 138,264 rollouts includes 98,641 incorrect outputs and brings SFT performance close to or above RL. | A count of generated trajectories cannot be interpreted as a count of purchased answers or gold derivations. |

## Earlier and adjacent supervision comparisons

- [Chatterjee et al. (COLING 2022), §6.2 and Tables 6–7](https://aclanthology.org/2022.coling-1.421.pdf#page=9) combine cross-entropy on equations with REINFORCE on answer labels for equation discovery, then train a separate solver. Among 8,846 training items, adding equations to 560 raises Graph2Tree downstream accuracy from 87.8% to 93.6% with beam exploration. The [160-label experiment in Appendix A.2](https://aclanthology.org/2022.coling-1.421.pdf#page=11) measures equation exploration during training, a different endpoint.
- [Zelikman et al. (2022), Table 2 and Appendix I](https://arxiv.org/pdf/2203.14465v2#page=8) use six GSM8K exemplars for prompting and bootstrap answer-checked rationales. GPT-J obtains 10.7% with rationalization versus 5.8% with direct answer fine-tuning. The reported 28.7% is the fraction retained for training after filtering, which understates the labels needed for checking.
- [Raghavendra et al. (ACL 2025), §3.2 and Fig. 5](https://aclanthology.org/2025.acl-long.1248.pdf#page=6) hold a 10k annotation budget fixed on Llama 3.1 8B. Reallocating 100 rows to SFT lifts GSM8K accuracy from ≈30% to ≈49% in the DPO pipeline. Preference pairs require candidate responses and comparisons.
- [H. Wang et al. (2025), Appendix C.3, Table 2](https://arxiv.org/pdf/2505.21908v2#page=18) split 236,192 diagnosis-coding cases. At 50% SFT, vanilla GRPO raises pass@1 from 44.6% to 52.8% while pass@8 falls from 75.3% to 64.2%. Their 95% SFT branch starts at 47.0% pass@1. These are large-scale split comparisons with task-specific rewards.
- [Guan et al. (2026), Tables II, VI and VIII](https://arxiv.org/pdf/2604.00442v2#page=7) use OR-Instruct-3K and Qwen2.5-7B. With Gurobi, mean accuracy is 60.48% for solver-outcome RL versus 59.38% for process SFT. In a separate COPT experiment, 100 problem–code pairs give 57.30% OptiBench accuracy, rising to 62.79% after RL. The reward includes formatting and execution. The study holds the outcome pool fixed.

## What counts as recovering the reasoning?

**Trace correctness conditional on a correct answer.** [Uesato et al. (2022), Table 1 and §3.1](https://arxiv.org/pdf/2211.14275v1#page=7) use a 70B model and majority voting over 96 samples on GSM8K. Five-shot prompting followed by final-answer expert iteration gives 23.5% final-answer error and 19.8% human-rated trace error among correct answers. Full SFT gives 22.3% and 11.4%. The trace estimates have substantial annotator disagreement. Table 3 gives a slightly different majority-vote number for the few-shot RL run. These paired figures use Table 1 throughout.

**Arithmetic and consistency.** [Kim et al. (COLM 2026), Table 3](https://arxiv.org/pdf/2605.12519v2#page=8) find that outcome GRPO after SFT on Qwen3-0.6B raises GSM8K accuracy from .446 to .760. Step arithmetic improves from .638 to .658 while agreement between the answer and trace conclusion falls from .821 to .621. Adding verifiable process rewards gives .763 accuracy, .905 step arithmetic and .889 consistency.

**Formal meaning.** [Sun and Meel (2026), Tables 3 and 6](https://arxiv.org/pdf/2610.14402v1#page=8) use 1,260 synthetic SFT items and 1,575 SAT-Bench RL items with DAPO. Removing a formula-equivalence reward yields 91.2% answer accuracy and 80.6% equivalence, versus 97.2% and 94.0% with it. Other reward components remain. [Singh et al. (2026), Tables 1 and 4](https://arxiv.org/pdf/2609.11085v2#page=5) deliberately compare candidates with matching solver verdicts. Of 950 translator outputs, 260 are non-equivalent to their reference. This selected sample does not estimate prevalence in general. On a contested subset, their verifier scores .907 AUROC against reference equivalence and .679 against panel-majority intent. Distinguish formal equivalence from agreement with the natural-language source.

**Matched correct cases.** [Li et al. (2026), §§5.3–5.4, Table 2](https://arxiv.org/pdf/2612.10679v1#page=8) score 100 logical reasoning items answered correctly by all three systems. Mean LLM-judged quality on a 1–5 rubric is 3.86 for the base model, 3.76 for outcome RL and 4.08 for structured SFT plus process RL. [Appendix C.2](https://arxiv.org/pdf/2612.10679v1#page=22) shows that the outcome baseline starts from the base model, so this comparison also changes initialization.

**Reward-model supervision.** [Lightman et al. (2023), Fig. 4a and §4.1](https://arxiv.org/pdf/2305.20050v1#page=8) vary synthetic labels on 1–200 candidate solutions per MATH problem. A process-supervised reward model with one labeled solution per problem and a final-answer-supervised reward model with 200 both solve ≈49% under best-of-500 selection. This is a striking comparison of candidate-level supervision for reranking. It gives no conversion for policy training on new questions.

## How to report the proposed measurement

For each \(s\in\{32,64\}\), let \(A_s(n)\) denote held-out accuracy after binary GRPO from the same \(s\)-example SFT checkpoint using \(n\) disjoint, distinct, newly answer-labeled questions. Set \(A_s(0)\) to the starting accuracy. Let \(T\) be the 128-example SFT accuracy under identical decoding. For a declared tolerance \(\delta\) and tested grid \(\mathcal G\), report

\[
n_s^*(\delta)=\min\{n\in\mathcal G:A_s(n)\ge T-\delta\},
\qquad
\text{answer labels per additional rich example forgone}=\frac{n_s^*(\delta)}{128-s}.
\]

Use 96 as the denominator for the 32-example start and 64 for the 64-example start. If a curve never reaches the target, report the largest tested budget and residual gap. If a curve crosses and recedes, show that behavior alongside the first observed crossing. With repeated runs, report uncertainty in the paired gap to the reference. A first observed crossing alone cannot establish statistical equivalence.

At the same budgets, report valid execution, correct verdict, semantic agreement with the reference, and the fraction of correct verdicts with an incorrect formalization. A comparison on questions both systems answer correctly helps control changes in which cases enter that last denominator. Report rollout counts, the fraction of groups with both reward values, and any label use for selection. These measurements distinguish supervision requirements from compute requirements and reveal when a correct verdict conceals a translation error.
