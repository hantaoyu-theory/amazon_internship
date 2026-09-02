# Related Work — OPSD / Self-Distillation failure & fixes (read 2026-06-17 → 06-20)

Our OPSD baseline = **Zhao et al. 2026, "Self-Distilled Reasoner", arXiv:2601.18734** (per-token forward-KL,
self-teacher conditioned on privileged context). ALL papers below build on or critique exactly this method.
CITATION HYGIENE: do NOT confuse with Penaloza et al. 2602.04942 ("π-Distill") — that uses frontier-trajectory
privilege + reverse-KL and explicitly assumes NO ground-truth answers. Our baseline is Zhao 2601.18734.

---
## GROUP 1 — OPSD degrades reasoning (diagnosis; 3 papers, 3 mechanisms, same root cause)

### [P1] Kim & Lee, "OPSD Compresses What RLVR Teaches", arXiv:2605.06188 (Yonsei)
- OPSD on thinking-math: gains "shrink and sometimes turn negative." **Compression, not correction.**
- Correct-only / Incorrect-only diagnostic: Correct-only preserves acc & cuts length ~29%; Incorrect-only damages acc (−6.6 Qwen3-8B, −10 AceReason). Forward-KL/JSD don't fix it.
- Mechanism: OPSD update = "teacher-preference reward, NOT an outcome reward" — a token is reinforced for matching the teacher even on a failed trajectory. "Correctness gates states, not token targets."
- Prescription: OPSD as a post-RL **compaction** stage (SFT→RLVR→OPSD), not an RL substitute.
- For us: explains why our OPSD ≈ base (can't correct wrong translations). Our OPSD is their "All-rollout" setting.

### [P2] Anon (ICML2026 FoGen workshop), "Rethinking OPSD for Thinking Models", OpenReview VhCJItwQHn
- Privileged OPSD degrades thinking models up to **−17% avg@16**; Qwen3-1.7B 0.372→0.308 (mirrors our 1.7B).
- KEY CONTROL: **unprivileged OPD HELPS (0.372→0.392); adding privilege reverses the sign.** Harm is privilege-specific, not on-policy-specific. Harm SCALES WITH PRIVILEGE DENSITY (full demo > answer-only).
- Mechanism: **"fork suppression"** — privilege flips per-token advantage NEGATIVE on self-correction tokens (But wait −1.96/−4.97, but −12.70), even in correct rollouts → fewer forks/deliberation. Worst at LONG budgets.
- Surface symptom = outputs get SHORTER (compression). (Contrast: our b1_4b gets LONGER/loops — see note.)
- For us: directly predicts our privilege-density result; instruct-vs-thinking dichotomy says thinking models (ours) are the harmed regime.

### [P3] Kim et al., "Why does SD (sometimes) degrade reasoning?", arXiv:2603.24472 (Microsoft/KAIST; "beanie00")
- Diagnosis: richer teacher conditioning `I(y*;c|x)` ↑ ⇒ epistemic-verbalization (wait/hmm/maybe) ↓ monotonically ⇒ shorter confident traces. **Helps low-diversity in-domain (chemistry), HURTS diverse/OOD (math).**
- Drops up to 40%; **Qwen3-1.7B −45.9%, 8B −12.1%** (smaller models hurt MORE — matches us).
- Killer experiment: SFT on 800 CORRECT traces — unguided(long) ≈ neutral, solution-guided(concise) COLLAPSES. Same correctness, opposite outcome = it's the epistemic density, not correctness.
- Fixed teacher (EMA 0.0) beats moving (moving = feedback loop compounding suppression). (Ours is fixed — good.)
- No fix proposed. **Flags the OOD-eval gap** — IID accuracy can stay intact/improve while OOD collapses.

### [Article] Tiwari, Sareen, Khatri, Agrawal, **R. Agarwal**, "Why On-Policy Distillation Works and Naive Self-Distillation Doesn't" (X long-form, 2026-06-20)
- THEORY: KL-reg RL optimum = reward-tilted student `π*(s)∝π_student(s)·e^{βR(s)}`. Distilling toward a teacher = KL-reg RL **iff teacher ≈ that optimum**. OPD teachers (bigger same-family / RL expert) are close → works. Self-distill teacher up-weights **response SHAPE not reward** (~70 nats to fabricated-reference responses regardless of correctness) → "dense signal pointing the wrong way."
- 3 measured failures of naive SD: (1) **hallucinated reference at inference** (cites gold/feedback it never got, up to ~100%); (2) collapsed hedging (86→<10 tokens); (3) OOD 6–25 pts below RL.
- NO easy fix: prompt-opt / loss-mods only help by reducing the distillation term toward RL. Pure RL wins overall. Positive pointers: POPE, FST (use privilege to improve the RL reward, don't distill it into weights).
- For us: authoritative explanation of our negative result. NOTE: we CHECKED — our students do NOT hallucinate references (0.0% tight match) because our anti-leak prompt forbids the trace from naming "the reference." So our prompt design sidesteps their failure #1.

---
## GROUP 2 — The FIXES (flip the teacher signal; 2 papers, strong results)

### [F1] Kim et al., "Rebellious Student (RLRT)", arXiv:2605.10781 (same group as P3)
- IDEA: on a CORRECT rollout, distilling toward the teacher OVERWRITES the student's own correct reasoning. So **read the signal in reverse**: amplify tokens where the student diverged from the teacher AND still succeeded ("self-driven exploration").
- LOSS: `w_RLRT = (π_student/π_teacher)^{sign(A)} = 1/w_RLSD`, GATED to z3-correct rollouts (r=1); on r=0 use plain GRPO (no teacher term). `A_RLRT_t = A·[(1−λ)+λ·clip(w,1−εw,1+εw)]`, λ_init=0.5.
- RESULTS: +8.9% avg over SD baselines; **+18% Qwen3-4B-Base**, +12% 8B-Base, shrinking to +2-3% on tuned 8B. SDPO/SRPO COLLAPSE on base models; RLRT > GRPO and > SD. The r=1 gate is load-bearing (RLRT-all collapses ~step 40).
- For us: our z3 binary = exactly the r∈{0,1} it needs. Largest gains in our weakest (small-model) regime.

### [F2] Shen et al., "AntiSD (Anti-Self-Distillation via PMI)", arXiv:2605.11609 (Xiaohongshu/CAS)
- IDEA: the per-token OPSD signal `u_t = logπ_T − logπ_S` IS conditional **PMI(token; privileged context)** — rewards shortcut tokens, penalizes deliberation. So **ASCEND** the divergence instead of descending it.
- LOSS: per-token advantage `−φ(u_t)`, `φ(u)=½(softplus(u)−log2)` (JSD ascent — sign-flipped, one-sided bounded on the over-sampled deliberation side; pure reverse-KL ascent COLLAPSES, the JSD bound is essential). **Entropy-triggered Schmitt gate** disables term when teacher entropy collapses (τ_down=0.93·H_warm). Additive with GRPO sequence advantage: `A_{i,t} = A_seq_i − λ·φ_t`, λ_max=0.5.
- RESULTS: reaches GRPO acc in **2–10× fewer steps, +2.1 to +11.5 pts**; default SD UNDERPERFORMS GRPO on all 5 models (4B–30B). **Qwen3-4B-IT default-SD collapses at step ~80, reward→0, length pinned at 32K cap = our b1_4b loop EXACTLY.**
- Unconditional sign-flip (applies to every rollout); binary correctness enters only as the teacher's feedback string + reference selection. No-teacher ablation → self-reinforcement collapse (gain is intrinsic to the PMI/privilege identity).
- For us: our PG path `adv_t = logπ_teacher − logπ_student` IS their u_t. Conversion = one-line `adv = −0.5*(softplus(u)−log2)` + entropy gate + z3 reward as A_seq. Cleanest drop-in fix.

---
## How the fixes map to our setup (portability)
- Both fixes need a per-rollout correctness signal → **our z3 verifier gives a clean binary, a better-specified version than their math proxies.**
- Both are GRPO-based (group rollouts + sequence reward). Our pure per-token-KL OPSD is the WEAKEST config per all papers; just **adding z3 reward as a GRPO sequence-advantage term** is a likely win on its own.
- Trainer change is small and lands on the existing policy-gradient/sampled-token path (advantage = logπ_teacher − logπ_student).
- **RISK (the real uncertainty):** these fixes restore *exploration on diverse tasks*. Autoformalization is LOW task-diversity (every problem = same NL→FOL transform), so per [P3]'s task-coverage finding the gains may be SMALLER here than on competition math. The cheap diagnostic (log epistemic-token count + length on existing runs) settles whether we're even in the harmed regime.

## Our novelty (honest framing)
- First study of privileged OPSD in **autoformalization with a hard verifier (z3)** — cleaner reward than math/MCQ.
- **5-point scale ladder (1.7B→32B)** showing harm is small-model-specific & washes out — wider than any single paper.
- **3 privilege-content tiers** (gold-FOL string → self-reasoning → frontier solver trace) showing privilege-density scales harm.
- B1 (reasoning+gold) = the STaR-rationalization × OPSD-token-KL "unfilled cell" — but it's a NEGATIVE result: filling it reproduces the failure, strengthening "privilege is the problem regardless of delivery."
- The b1_4b non-terminating-loop is an inference-time manifestation of the explosion mode that [F2] only shows as a training curve.

---
## TIER-3 (output-as-privilege) IS UNSTUDIED — the novelty (verified 2026-06-24 vs primary sources)
Surveyed all 7 OPSD papers on ONE axis: does the teacher get gold ANSWER/OUTPUT-only (our Tier-3) or a full gold REASONING demonstration (our Tier-1)?
| paper | privilege | Tier-3 analog? | maps to |
|---|---|---|---|
| Zhao 2601.18734 (OUR base method) | full CoT ref solution (`y*=CoT+Answer`, Fig 1/2) | NO (mentions "ground-truth answer" once, never runs it) | **Tier-1** |
| OPSD-Compresses 2605.06188 | "Reflection from GT" (reasoning) | no | Tier-1 |
| AntiSD 2605.11609 | full verified reasoning trace | no | Tier-1 |
| RLRT 2605.10781 | correct rollout (reasoning); RLSD baseline=scalar | weak/ablation | Tier-1 |
| RLCSD | full CoT solution | no | Tier-1 |
| Kim 2603.24472 | c=s full solution; c=s\think ablation | partial (ablation, scalar-ish) | Tier-1 |
| VhCJItwQHn | dense full demo; "sparse"=answer-only rung | partial (ablation, scalar) | Tier-1 |
**FINDING: every paper's HEADLINE privilege = our Tier-1 (reasoning demo). NO paper uses a Tier-3-style output privilege as its main setting.** The 2 with an "answer-only" rung use a SCALAR math answer as a minor ablation — not a true analog.
**WHY Tier-3 is novel (scalar-vs-structured gap):** in math/code the gold ANSWER is a scalar (e.g. AIME integer) — conditioning a teacher on it carries ~no info, so everyone uses the reasoning trace instead. In autoformalization the gold OUTPUT (the FOL) IS the full structured target — so "privilege the teacher with the gold output" = "hand it the exact thing-to-produce," which is information-rich and has NO analog when the answer is a number. Our Tier-1 (235B derive→verify→repair trace) is the faithful port of Zhao; our **Tier-3 (gold-FOL-output) is the novel conditioning Zhao gestured at ("ground-truth answer") but never instantiated**, made substantive by our structured target.
**THE RESULT THAT MATTERS:** the novel Tier-3 BEATS the standard Tier-1 on faithfulness (4B 69.3>62.0, 8B 70.3>61.7) — opposite of naive "more privilege = better," and CONSISTENT with the density-harm papers (VhCJ/Kim: denser reasoning privilege → more harm). Contribution = a new privilege type, enabled by structured-output tasks, outperforming the established reasoning-trace privilege.

---
## Sequent-Prover (OpenReview DLMqDyHLTu) — our CLOSEST-RELATIVE recipe (read 2026-06-24)
"Sequent-Prover: Training Agents for Formal, Checkable SMT-based Reasoning." Method = verifier-conditioned trajectory distillation: sample multi-turn SMT-LIB scratchpad rollouts from a DeepSeek-v4-Flash teacher (teacher sees ONLY the problem, NOT gold; gold used post-hoc to filter), keep the Gold tail (correct+executable+non-trivial+grounded), then SFT (token-level CE/MLE on model actions, solver observations masked) + trajectory-level DPO (Gold vs Silver/Rejected, β=0.1). Students Qwen3.5-4B/9B, 3.6-27B.
Datasets: TRAIN 14,307 curated trajectories (10,785 Gold/2,995 Rej/464 Silver). EVAL 37 benchmarks / 7,254 problems — INCLUDING ProofWriter, FOLIO, ProntoQA, RuleTaker, AR-LSAT, ZebraLogic + math (GSM8K…) + NLI/MCQ/QA. (Our OOD set ⊂ theirs.)
**RELATIONSHIP TO US (corrected — earlier verbal answer was wrong):** our DEFAULT Tier-1 trace generation (gen_solver.py) IS essentially the Sequent-Prover recipe: teacher (235B) sees only NL not gold, runs a genuine multi-turn z3 verify→repair loop, gold ANSWER used only as the repair-stopping target, traces filtered to Gold; even our Gold/Silver/Rejected labeling + DPO design are FROM Sequent-Prover. NOT a difference: solver-interaction and unprivileged-teacher (I had wrongly claimed our T1 teacher was gold-FOL-privileged — that's the --privileged ABLATION, which did NOT produce traj_solver.jsonl).
**GENUINE differences:** (1) action format — theirs = explicit SMT-LIB tool-use agent transcript; ours = NL→FOL CoT with z3 run externally on the extracted block. (2) teacher model (DeepSeek-v4-Flash vs Qwen3-235B). (3) scale (14k/37-bench vs 1200/ProverQA). (4) they pair SFT+DPO as the headline; we run them as separate arms.
**OUR NOVELTY vs them is NOT the trace generation** (that's theirs) — it's (a) using the solver-grounded trace as an ON-POLICY OPSD teacher context (they do SFT+DPO, no on-policy self-distillation), and (b) the Tier-3 gold-OUTPUT privilege + the finding Tier-3 > Tier-1. Sequent-Prover = the off-policy SFT/DPO-on-solver-traces baseline our Tier-1 SFT/DPO cells essentially reproduce.

---
## Apple SSD (arXiv:2604.01193) — the NO-PRIVILEGE self-distillation anchor (read 2026-06-25)
"Embarrassingly Simple Self-Distillation Improves Code Generation" (Zhang, Bai, Zheng, Jaitly, Collobert, Y. Zhang — Apple; same group as the "Unmasking OPD" 2605.10889 paper). TASK: code generation (LiveCodeBench), NOT autoformalization.
METHOD (SSD): (1) sample N solutions from the FROZEN base model at HIGH train temperature (T_train=2.0) + truncation; keep them RAW/UNVERIFIED (no exec, no filter, no teacher). (2) plain cross-entropy SFT on those samples. (3) decode at lower eval temp. The ONLY "privilege" is the temperature GAP between sampling and target (= a sharpened self-distribution). NOT on-policy (one-shot offline SFT from frozen base), teacher==student, no gold/reasoning/hint/verifier/RL.
RESULTS: Qwen3-30B 42.4→55.3 pass@1 LCB (+12.9pp); gains concentrate on HARD problems; pass@5 gains > pass@1 (diversity PRESERVED, not collapsed). Works 4B-30B, instruct + thinking.
MECHANISM (the transferable bit): "precision-exploration conflict" — code has LOCK positions (must be exact) and FORK positions (benefit from exploration); SSD does "support compression + within-support reshaping" (sharpen distractor tails at locks, keep diversity at forks), NOT uniform entropy collapse.
RELEVANCE TO US: (1) the ZERO-PRIVILEGE extreme of our privilege spectrum — and the ONE way to do genuinely-no-privilege self-distillation that ISN'T degenerate (our no-priv OPSD has KL=0; SSD's temperature-gap gives a non-trivial target via offline SFT). The clean "self-improvement floor" baseline. (2) Their lock/fork framing EXPLAINS our results: FOL is almost ALL locks (predicate/operator/quantifier syntax must be exact for z3), few forks — same reason VhCJ fork-suppression doesn't hurt us; suggests privilege helps by sharpening lock positions (z3-parse/operator errors). (3) Their related work explicitly separates "privileged-info / feedback-conditioned teachers / additional context" (= our Tier-1/2/3) from plain self-distill → SUPPORTS our novelty (gold-OUTPUT-as-privilege unexplored). CAVEATS: code (exec-verified) not logic-faithfulness; no faithfulness metric; one-shot offline not on-policy. = contrast/baseline + mechanism intuition, not a competing method.

CONFIG VERIFIED vs our run (2026-06-26, arXiv HTML §2–3.4 + github.com/apple/ml-ssd): paper's BEST TRUNCATED setting = **T_train=2.0, top-k=10, N=1, raw/unfiltered, plain SFT** — our run_ssd.sh matches ALL of these EXACTLY. Paper SWEEPS T_train∈{0.5,0.7,1.0,1.5,2.0}. ONE DEVIATION: paper's best **T_eval=1.1** (pass@1 ridge T_eval∈[0.8,1.1], n_repeat=10), WE eval greedy (T=0). ⚠️ SSD's headline is that the benefit is EVAL-TEMPERATURE-DEPENDENT → greedy may UNDERSTATE SSD. So our "SSD≈base floor on FOL" must be confirmed at T_eval=1.1 to be reviewer-proof (inst2 re-eval queued: SSD ckpt + base both @T1.1, 3 seeds, INSTRUCT_INST2_SSD_TEVAL.md). OUR RESULT REVERSES THE PAPER on FOL: SSD improves code (+12.9pp) but ≈base / decays-with-training on NL→FOL — because at T=2.0 unverified code is often-runnable (useful mode) while unverified FOL is noisy/wrong (distilling toward noise). Task-dependence = a point FOR our ladder: where unverified samples are unreliable, the gain must come from privileged GOLD.
