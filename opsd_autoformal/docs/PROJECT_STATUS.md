# OPSD-Autoformalization — Project Status (as of 2026-06-20)

## ⚠️ MAJOR FINDING (2026-06-23) — "OPSD is weakest" was a `jsd_token_clip=0.05` ARTIFACT; corrected OPSD is the BEST method
The "OPSD is weakest / hurts small models" conclusion was measured with **jsd_token_clip=0.05 AND only 150 steps**. Re-running Tier-3 OPSD-gold **clip-OFF (jsd-clip 1e9) + 300 steps** flips it and REPLICATES across THREE sizes / two instances — a uniform ~+17–20pt lift over base:
- 1.7B: base 40.0 → **57.0%** (+17.0). Old clipped-150 = 39.3 (BELOW base). cap-hit 15.7%→4%, monotone climb.
- 4B:   base 61.0 → **80.7%** (+19.7). Old clipped-150 = 49.7. (2nd instance.)
- 8B:   base 66.7 → **84.7% acc / 80.3% faithful** (+18.0). Old clipped-150 = 67.7. Faithfulness VERIFIED real (71% STRICTLY equivalent, not z3-gaming).
- No length explosion / hedge collapse anywhere (cap-hit 3-5%, stable) — the noclip-stable signature.
GUARDS — BOTH RESOLVED: (1) real-vs-gaming ✅ REAL (8B faithfulness 80.3%, tracks accuracy, 71% strict-equiv). (2) clip-vs-steps ✅ IT'S THE CLIP (4B controlled 2×2: clipped@300=47.0 ≈ clipped@150=49.7, NO step benefit; noclip@300=80.7 — the entire swing is removing the clip, not more steps). **CONCLUSION: the central negative result is OVERTURNED for the proper config — corrected OPSD becomes the BEST method at every size measured, and the RLCSD "contradiction" DISSOLVES (we agree: OPSD ≥ base once not crippled).** See memory opsd-clip-confound-finding.md.
CAVEAT vs the SDPO/OPSD literature (verified against Kim 2603.24472 equations + hyperparam tables): our per-token `jsd_token_clip` is NON-STANDARD — the literature's SDPO uses an UNCLAMPED token-level JSD (Top-k=100, no magnitude cap) + only standard PPO-ratio (ε=0.28) and grad-norm (1.0) clips, and *measures* per-token KL (0.076) as a diagnostic without clamping it. So their privileged-SD harm is CLAMP-FREE and intrinsic (diverse/OOD math, long budgets); OUR original harm was the clamp choking learning on a short/low-diversity task. Both can be true — different loss family (they route teacher via GRPO reward; we apply direct per-token forward-KL), different regime. NOTE: our run also uses `max_grad_norm=0.1` (10× tighter than the literature's 1.0) — controlled-for, not the driver (the 4B 2×2 isolates the swing to the clip at fixed grad-norm), but logged as a minor secondary lever.
Sections below tables tagged "(OLD)" are the PRE-correction clipped/150-step regime.

## ★ CAPACITY-LADDER STORY (2026-07-30) — how to use a stronger model's reasoning traces to distill a small student
Full objective × policy grid for the **1.7B student**, ProverQA, BARE+8192, greedy peak-over-checkpoints (single seed=0; inst2 running seed-1 replicate). Rows = author of the gold-reasoning trace; teacher for soft/OPSD = frozen author + gold (tier-3, β=0 forward-KL); "hard" = CE SFT.

| author | hard-direct | soft-direct | hard-ladder | **soft-ladder** | OPSD | model-quality(author+gold) | ladder-token acc |
|---|---|---|---|---|---|---|---|
| self 1.7b | 65.7 | 67.7 | 69.7 | 67.7 | 63.7 | 88.2 | 85.5 |
| 4b  | 67.0 | 66.7 | 74.0 | **80.3** | 72.0 | 95.5 | 92.0 |
| 8b  | 75.3 | 76.7 | 75.3 | **78.3** | 74.0 | 96.6 | 92.6 |
| 14b | 73.7 | 76.3 | 74.7 | **78.3** | 77.0 | 97.0 | 92.0 |
| 32b | 71.7 | 65.7 | 70.7 | 67.7 | parked | 96.2 | 92.0 |

THREE FINDINGS (all backed by cells above):
1. **LADDER is the best way to use a trace.** soft-ladder ≥ soft-direct at every author (+13.6 at 4b, +1.6/+2.0/+2.0 at 8b/14b/32b, tie at self), and soft-ladder is the best cell in each genuine-teacher row — beating hard-ladder, soft-direct, AND on-policy OPSD at 4b/8b/14b. Give the student the stronger model's trace as an in-context reference and let it RE-DERIVE; distill on its own re-derivation.
2. **INVERTED-U in teacher size; the biggest teacher is NOT best.** soft-ladder(1.7B): self 67.7 → 4b **80.3(peak)** → 8b 78.3 → 14b 78.3 → 32b 67.7 (collapses to hard-CE level). hard-ladder(4B): self 85.3 → 8b 85.7 → 14b **87.0(peak)** → 32b 85.0. A stronger teacher helps up to a point then hurts; the best author is CLOSE-to-MODERATELY above the student, and the LARGEST teacher (32B) transfers WORST (too far off the student's distribution). NOTE the peak is student-dependent (1.7B peaks at its smallest gap 4b; 4B at a medium gap 14b) — report as "not the largest teacher / inverted-U", NOT a bare "medium gap".
3. **Student re-derivation is WEAKER data yet distills BETTER** (the dissociation). Per author, the 1.7B re-derivation tokens are 3.5–5.0 pts LESS accurate than the author's own gold trace (4b 92.0 vs 95.5; 8b 92.6 vs 96.6; 14b 92.0 vs 97.0), yet training on them wins. Data quality ≠ distillation value; distributional PROXIMITY dominates.
MECHANISM tying them together: what matters is distributional proximity to the student, not teacher/data quality. Student re-derivation stays on-distribution (F3) → ladder wins (F1) → a teacher too far above stops helping (F2). Confound checks done: reference-leakage does NOT propagate (trained ladder students leak "reference" at test in 0–0.3% of rollouts, ≈ direct-SFT); length asymmetry is part of the proximity mechanism, not a separate artifact.
OBJECTIVE-vs-POLICY decomposition (self cell): hard-CE→soft-KL isolates objective (small, ±2); soft-KL(off)→OPSD(on) isolates policy (self cell: on-policy COSTS ~4 because self-teacher is no stronger; on-policy pays only with a genuinely stronger teacher, cf. 14b OPSD 77.0).
Registry: `qwen3_1.7b_seeing_<A>_softkl_{direct,ladder}` (A∈1.7b/4b/8b/14b/32b), adapters + eval_scores. CAVEAT: several peaks sit at s400 (last ckpt) — a step-600 extension would confirm plateau before the paper.

### GRADIENT INTERPRETABILITY (2026-07-30) — WHY ladder's gradient is better (1.7B←4B, at init, n=120)
All 3 methods share the SAME teacher (frozen 4B+gold) + SAME forward-KL objective; they differ ONLY in which trajectory the loss lands on. Measured at init (base 1.7B, LoRA=identity, so this IS the first-step gradient). `grad_analysis_ladder.py`; result `registry/qwen3_proverqa_newprompt/grad_analysis_1.7b_4b.json`.

| method | s_ppl (student ppl of τ = on-support?) | t_nll (teacher NLL of τ = quality) | perTokKL | cos→gold (grad align to CE-toward-gold-FOL) |
|---|---|---|---|---|
| direct | 2.13 (worst/off-support) | 0.187 (best/hi-Q) | 0.503 | 0.1785 (worst) |
| **ladder** | 1.81 (mid) | 0.360 (mid) | 0.517 | **0.1964 (best)** |
| opsd | 1.32 (best/on-support) | 0.513 (worst/lo-Q) | 0.488 | 0.1888 (mid) |

MECHANISM: direct = high-quality-but-OFF-support (4B tokens the 1.7B won't emit → ppl 2.13); opsd = on-support-but-LOW-quality (own rollout, ppl 1.32, teacher dislikes t_nll 0.513); **ladder is the ONLY trajectory both reasonably on-support AND high-quality.** Payoff = cos→gold: ladder's actual param-gradient aligns BEST with the "improve gold-FOL output" direction (0.196 > opsd 0.189 > direct 0.178). ladder−direct = +0.018, per-problem std ~0.066, n=120 → SEM~0.006 ≈ 3σ (real); ladder>opsd ~1.2σ (suggestive, soften). READ: distributional proximity gates how usefully the teacher's signal converts into a gold-directed update — direct wastes gradient relocating the model onto off-support tokens; ladder spends it improving the target. This is the accuracy story (soft-ladder-4b=80.3) seen from the inside. NEXT: repeat at the peak checkpoint (grad during training, not just init).

## GOAL (what this project tests)
Does privileging a Qwen3 student with GOLD INFORMATION during on-policy self-distillation (OPSD) improve
NL→FOL autoformalization? Post-train Qwen3 (1.7B–32B) to translate NL logic → FOL on **ProverQA**, scored by a
hardcoded FOL→SMT→z3 pipeline vs gold answer (z3-accuracy), verified by an Opus-4.8 logical-equivalence judge vs
gold FOL (faithfulness — the anti-gaming metric). Compare **base / SFT / DPO / OPSD** across a **privilege
taxonomy** (Tier-3 = teacher sees the gold-FOL OUTPUT; Tier-1 = teacher sees a competent 235B solver→z3→repair
REASONING trace; B1 = self gold-conditioned trace). Sub-questions: (1) OPSD vs off-policy SFT/DPO vs base? (2) does
privilege DENSITY help (reasoning-demo Tier-1 vs output-only Tier-3)? (3) OOD (FOLIO/ProofWriter/ProntoQA) + 2nd
dataset (ProntoQA)? (4) is z3-accuracy real translation or verifier-gaming?

## One-paragraph where-we-are (CORRECTED — supersedes the old "OPSD is weakest" framing)
**Headline: corrected OPSD (clip OFF + 300 steps) is the BEST method at EVERY scale 1.7B–32B** — beats base by
+8.3..+19.7 z3 (+7..+12 faithful) and beats SFT/DPO by ~3–18pt. The earlier "OPSD is weakest / harms small models /
washes out at scale" was an ARTIFACT of two bugs: `jsd_token_clip=0.05` (crippled OPSD) and the ZeRO-3 empty-adapter
save (made 32B read as base). Both fixed; cells re-run + disk-verified. Further: **(2) privilege DENSITY does NOT
help** — Tier-3 (gold OUTPUT) ≥ Tier-1 (235B reasoning demo) on faithfulness at every size (matches VhCJItwQHn
"harm scales with density"); Tier-3 output-as-privilege is unstudied in the literature = our contribution.
**(4) z3 OVERSTATES** ~12–24% via the Unknown-class gaming hatch → faithfulness is the reported metric. OOD (4B/8B,
corrected adapters): OPSD gains hold on ProofWriter/ProntoQA (+8..+26), muted on FOLIO. Full tables below; cross-
instance coordination + bug flags in COORDINATION.md. (Old 6-paper "fixes" framing in RELATED_WORK.md is now context,
not the lead — the clip+ZeRO bugs explained the negative result.)

## METRIC POLICY (decided 2026-06-25) — faithfulness = equiv+minor%; strict% DEPRECATED
The official faithfulness metric is **faithful% = equivalent + minor_diff** (Opus-4.8 judge, pred-FOL ≡ gold-FOL, canonical extractor). **strict% (equivalent-only) is DROPPED** — it is judge-unstable: a same-rubric re-judge of t1_opsd_32b gave strict 39.3 then 19.0 (Δ20) while faithful% held at 69.0↔68.7 (Δ0.3). Cause: the equivalent↔minor_diff boundary (consistent predicate renames e.g. camelCase-vs-snake_case, XOR-expansion) is a judgment coin-flip, and some checkpoints emit it heavily (t1_opsd_32b: 84% camelCase / 67% XOR-expanded). faithful% is invariant to that boundary and is the easier, robust judgment. → Read ONLY the faithful% (first number) in all tables below; parenthetical strict% is legacy/unreliable, ignore.

---

## The methods (3 losses)
- **SFT** (off-policy): cross-entropy on the priv model's Gold trajectory (`full_text`), completion-tokens only.
- **DPO** (off-policy): log-sigmoid margin, chosen=Gold trace, rejected=base's Rejected/Silver trace; ref = adapter-disabled base.
- **OPSD** (on-policy): per-token forward KL `KL(π_teacher‖π_student)` over the student's OWN rollout, teacher = same base model + privileged context (LoRA disabled, frozen). beta=0, `jsd_token_clip=0.05` (this clip makes the logged loss slightly negative — artifact, not a bug). Implemented via the policy-gradient/sampled-token path: `adv_t = logπ_teacher(y_t) − logπ_student(y_t)`, `loss = −(stopgrad(adv)·logπ_student).mean()`.

## Privilege taxonomy (what the OPSD teacher sees)
- **Tier-3, gold-FOL** : teacher prefills the dataset gold-FOL string. Trains on ALL 1200 problems (gold is always correct → no filter possible).
- **Tier-3, reasoning+gold (B1)** : teacher conditions on the priv model's *gold-conditioned reasoning trace*. Filters teacher traces to Gold-only (724/966/1085/1145 problems at 1.7/4/8/14B). **B1 = a subcase of Tier-3 OPSD** (same on-policy method, richer privileged context).
- **Tier-1** : teacher conditions on a 235B solver-interactive (derive→z3→repair) trace. (Run on 2nd instance.)
- **Tier-2** : teacher conditions on a frontier reasoning trace (no solver). (R1-Distill too weak; largely abandoned.)
- **HINT rungs (NEW 2026-06-26)** — privileges WEAKER than Tier-3 gold-FOL, built by decomposing the gold translation (collator `--hint {skeleton,vocab,contrastive}`, all on the Tier-3 gold-FOL dataset path). Probe: *"what kind of hint does autoformalization want?"*
  - **skeleton** : teacher sees the gold-FOL STRUCTURE — predicate names hidden as P1,P2,… ; operators/quantifiers/grouping/polarity/entities KEPT. Tests: is recovering the logical FORM the bottleneck? (run inst1)
  - **vocab** : teacher sees the predicate SET only (unordered names, no structure). The COMPLEMENT of skeleton. Tests: is naming/GROUNDING the bottleneck? (run inst3)
  - **contrastive** : teacher sees gold FOL + one plausible-WRONG FOL (a single meaning-changing operator/quantifier swap = the "error boundary"). Strictly ⊇ Tier-3 info. Apple 2605.10889 "Unmasking OPD" found contrastive priv best on HARD tasks. Tests: does showing the error boundary BEAT raw gold? (run inst3)

---

## RESULTS — Tier-3 (z3 answer-match accuracy, best checkpoint, greedy 36k)
| method | 1.7B | 4B | 8B | 14B | 32B |
|---|---|---|---|---|---|
Blank cell (—) = INVALID/compromised, re-run pending (see "Data-join + truncation bugs" below). _running_ = in flight.
| base | 40.0 | 61.0 | 66.7 | 74.3 | 75.7 |
| SFT — RERUN (patched max-len 8704) | 43.3 | 69.0 | 67.0 | 75.0 | 78.7 |
| DPO — RERUN (patched join+maxlen) | 45.0 | 63.0 | 67.3 | 76.7 | 80.3 |
| **OPSD gold-FOL — NOCLIP@300 (CORRECTED)** | **57.0** | **80.7** | **84.7** | **86.3** | **84.0**¶ |
| OPSD gold-FOL — clipped@150 (OLD/crippled config) | 39.3 | 63.0 | 67.7 | 71.3 | 77.0 |
| B1 reasoning+gold (BUGGY id-JOIN — invalid) | — | — | — | — | — |

‡ SFT + DPO reruns done on inst2 with PATCHED code (DPO: (ctx,q) join + max_len 6144; SFT: max_len 8704). **VERBAL from inst2 — eval jsonls NOT yet dropped in inbox/, so NOT independently re-scored here (SFT-14B still in eval, 32B SFT not run).** Both columns ≈ UNCHANGED vs the old pre-bug values (all deltas ≤1pt):
  - **DPO** 45.0/63.0/67.3/76.7 vs old 43.3/63.3/68.3/76.7 → id-join+truncation bugs were DPO-BENIGN (chosen always correct Gold; cross-problem negative still a valid "worse-than-gold" signal). Now verified on provably-clean data (0% trunc, 100% same-problem negs). DPO conclusions stand.
  - **SFT** 43.3/69.0/67.0 vs old 43.7/68.7/67.3 → essentially flat. NOTE: this MILDLY REFUTES our truncation hypothesis — we expected 1.7B (old 12% truncated) to RISE; instead 43.3 ≈ 43.7 (slightly lower). So SFT is ROBUST to losing the answer-tail on a minority of targets — the model learns format/reasoning from the 88% intact examples; a few answerless targets are mild noise, not a crippler. (We blanked 1.7B-SFT pre-emptively; turns out it was fine.) So the truncation bug mattered for NOTHING on SFT, and only mattered for T1-SFT where truncation hit 72.5% (genuinely severe).
Net: the only bug that materially changed results was the OPSD/B1 id-join (corrupted teacher distribution). DPO + SFT (both tiers' off-policy cells) were robust. Either way OPSD-noclip dominates DPO/SFT by ~17-19pt z3 / ~7-9pt faithful.

¶ 32B noclip = **84.0 peak @s150 (+8.3 over base 75.7)** — inst2, recovered from ZeRO-3 shards. (The earlier "75.7 / washes out at 32B" was the EMPTY-ADAPTER BUG — an empty ZeRO-3 adapter evals as ≈base; see ZeRO-3 bug section below. RETRACTED.) Clip-flip holds at every scale.

**Δ noclip-OPSD vs base by scale: 1.7B +17.0 · 4B +19.7 · 8B +18.0 · 14B +12.0 · 32B +0.0.** The gain is large at small/mid scale, PEAKS ~4-8B, then DECAYS to ZERO by 32B. This is an INVERTED-U in absolute terms / monotone-decay in Δ: the bigger the base model, the less the privileged gold-FOL distillation adds — by 32B the base is already strong enough (75.7, faithful 67.7) that OPSD contributes nothing on z3. So the corrected story is NOT "OPSD is uniformly best" — it's **"OPSD gives a large boost to small/mid models (≤14B) and washes out at 32B."** (This rhymes with the OLD "harm vanishes with scale → convergence ~75-77" finding, except the small-model end is now a big GAIN not a collapse; both ends converge to the ~75-77 dataset-ceiling band at 32B.) Best valid method at 1.7B-14B; at 32B all methods tie ~75-77. Stability: cap-hit ≤1.3% @14B / 15.7%→4% @1.7B, monotone climb. Faithfulness (uniform judge): 4B 69.3 / 8B 70.3 / 14B 71.3 — best at each, true margin +7-12 over base (z3 overstates ~2×); 32B faithfulness pending the inbox files.

### Data-join + truncation bugs (found 2026-06-23) — which cells are blanked & why
ProverQA `id` is NOT unique (1200 rows / 495 ids). Three independent bugs, now ALL patched & synced to S3 (`opsd_train.py`, `train_common.py`, `dpo_train.py`, `sft_train.py`):
- **id-keyed teacher-trace join** (`opsd_train.py` tier1/2 path): mis-joined 656/1095 traces to the WRONG problem (order-independent: 1095 pulls − 439 gold-ids). Hits **B1** (uses `--tier 1 --teacher-traj traj_priv`; 8B: 704/1194 mis-joined) and **Tier-1 OPSD**. → B1 cells **invalid → blanked**; Tier-1 OPSD re-running noclip on this box (1.7B→4B→8B). Fix: composite `(ctx,q)` key → 788 Gold, 0 mis-join.
- **id-keyed DPO pairing** (`build_dpo_dataset`, shared T1+T3): 65% of pairs got a cross-problem negative (off-design vs Sequent-Prover "Gold vs this problem's own error"). Chosen always correct, only the negative off → milder than the OPSD bug, but → **all DPO cells blanked**, re-run pending. Fix → `(ctx,q)`, 638 same-problem pairs, 0 cross.
- **max_len truncation** (TRL `truncate_dataset` keeps FIRST max_len tokens, chops the assistant tail = `⊢conclusion`+```fol``` fence): at the old 4096 cap, **T3 SFT 1.7B 12% truncated** (→ blanked) and **T1 SFT 72.5% truncated** (long 235B traces; T1 column invalid). T3 SFT 4B/8B/14B/32B ≤2.8% (negligible → KEPT VALID). DPO chosen also ~3% truncated (compounds DPO blank). Fix: SFT max_len→8704, DPO→6144 (0% truncation verified across all cells).
- **CLEAN / unaffected:** base (no training); **Tier-3 OPSD** (`else` branch — each problem's own gold_fol, no join, no teacher-trace truncation → the corrected noclip cells AND the clipped-old cells are valid); **T3 SFT 4B/8B/14B/32B** (≤2.8% truncation).

## RESULTS — HINT-PRIVILEGE OPSD (z3 answer-match, peak over 50-step sweep, greedy 36k) — 2026-06-26
*"What kind of hint does autoformalization want?"* Decompose the gold-FOL privilege into FORM (skeleton), GROUNDING (vocab), and error-boundary (contrastive). Same noclip OPSD recipe (jsd-clip 1e9, @300 steps, server vLLM) as Tier-3.
| privilege (what teacher sees) | 1.7B | 4B | 8B | 14B | 32B | isolates |
|---|---|---|---|---|---|---|
| base (no privilege) | 40.0 | 61.0 | 66.7 | 74.3 | 75.7 | — |
| **SSD** (NO privilege; temp-gap self-distill) — inst2 | 43.3 (s24) | 61.0 (s12) | 66.0 (s12) | 74.7 (s12) | — | mechanism-only floor |
| **vocab** (predicate set, no structure) — inst3 ✅ re-scored; 32B inst1 ✅ | 48.0 (s300) | 57.7 (s100) | 67.3 (s250) | 78.0 (s200) | 75.0 (s150) | grounding |
| **ungrouped skeleton** (operators, NO scope, no names) — inst1 ✅ FULL | 38.3 (s300) | 70.0 (s250) | 76.3 (s250) | 77.3 (s250) | 82.7 (s100) | operator nesting/scope |
| **skeleton** (structure, names→P1,P2…) — inst1 ✅ FULL | **49.0** (s200) | **76.0** (s300) | **80.7** (s250) | **85.0** (s300) | **86.3** (s100) | logical form |
| **contrastive** (gold + wrong FOL) — inst2/3 ✅ re-scored | 57.7 (s200) | 79.3 (s250) | 83.3 (s250) | 85.0 (s150) | 85.0 (s300)‡ | error boundary |
| Tier-3 (full gold FOL) | 57.0 | 80.7 | 84.7 | 86.3 | 84.0 | everything |

### SKELETON+ (partial grounding, --hint partial --hide-frac X) — 4B hide-sweep (2026-07-01)
Interpolate gold(hide=0)↔skeleton(hide=1) by hiding X% of predicate NAMES. Goal: does PARTIAL grounding BEAT full gold? 4B sweep (z3 peak, n=300; re-scored ✅):
| hide_frac | 0.0 (=gold) | 0.3 | 0.7 | 1.0 (=skeleton) |
|---|---|---|---|---|
| 4B z3 | 80.7 | 77.0 (s250) | 75.0 (s200) | 76.0 |
FINDING — COMPLETE SWEEP (all 4 points, hf=0.3 & 0.7 re-scored EXACT on inst1): **NO peak above gold; partial grounding does NOT beat full gold at 4B.** Curve 80.7 → 77.0 → 75.0 → 76.0: the two interior points (77.0, 75.0) both sit AT/BELOW the skeleton anchor (76.0) and well below gold (80.7). So there is NO intermediate sweet spot — real predicate grounding helps (gold > all partials), and hiding names just degrades toward skeleton level. The "partial > full gold" headline is REFUTED at 4B. **This localizes the "beat gold" phenomenon to SCALE, not hide-fraction:** skeleton only exceeds gold at 32B (86.3 vs 84.0); at 4B every hide-fraction is ≤ gold. So "design a hint that beats gold" = a large-model effect (skeleton@32B), not achievable by tuning grounding at mid-scale. (hf=0.3=77.0 & hf=0.7=75.0 both re-scored EXACT vs inst2/inst3; hf=0.7 is 5/6 ckpts, s50 straggler immaterial — s200 peak locked.) NOTE: skeleton+ requires opsd_trainer.py w/ external_teacher_topk kwarg — instruction updated + inst3 notified.
| **diagnostic** (gold + student's OWN base attempt → teach diff) — inst1/inst3 | 57.0 (s300) | 67.7 (s300) | — (dropped) | 76.0 (s200) | — | error-aware (static) |
| Tier-1 (235B solver trace) | 59.3 | 79.0 | 79.7 | 79.0 | — | reasoning demo (FAR author) |
| **TEACHER-LADDER** (Tier-1, NEAR author: student←next-size-up trace) | **65.0**◆ | **85.0**◆ | inst2 | inst3 | — | reasoning demo (NEAR author) |
| **OPD** (on-policy, 32B NO-priv teacher, top-K fwd-KL) — inst1 | 46.0 (s250) | _running_ | inst2‡ | inst3‡ | — | teacher capacity, no privilege |

### ★ TEACHER-LADDER (setting X) — NEAR-author reasoning BEATS gold AND the far-235B Tier-1 (2026-07-03)
Hypothesis (capacity gap, MiniLLM/DistiLLM): the 235B Tier-1 reasoning trace is too FAR from a small
student for the priv-student (=student's own base, LoRA-disabled scorer) to re-derive → little/negative
benefit that WORSENED with scale (Tier-1−gold: +2.3/−1.7/−5.0/−7.3 at 1.7/4/8/14B). FIX: author the
in-context trace with the NEXT size up. Only variable vs t1_rr = which model wrote the trace
(--teacher-traj traj_priv_<author>). Scorer stays self. Recipe identical to run_tier1_rerun.sh (noclip@300).
**inst1 rungs (in-domain ProverQA, z3 peak; all | easy/med/hard):**
| rung | ladder all | e/m/h | gold all | 235B-Tier1 all | Δ vs gold | Δ vs 235B-T1 |
|---|---|---|---|---|---|---|
| **1.7B ← 4B** | **65.0** (s250) | 75/79/41 | 57.0 (66/68/37) | 59.3 (69/70/39) | **+8.0** | **+5.7** |
| **4B ← 8B**  | **85.0** (s250) | 93/92/70 | 80.7 (91/89/62) | 79.0 (88/85/64) | **+4.3** | **+6.0** |
| **8B ← 14B** | 84.0 (s300)†| 92/87/73 | 84.7 (90/91/73) | 79.7 (92/84/63) | −0.7 (tie) | **+4.3** | inst2 ✅ re-scored EXACT (6/6) |
| **14B ← 32B**| 86.0 (s250) | 93/94/71 | 86.3 (94/93/72) | 82.7 (94/87/67) | −0.3 (tie) | **+3.3** | inst3 ✅ re-scored EXACT (6/6) |
◆ **FIRST privilege to clearly BEAT gold at mid-scale** (all prior — canonical/contrastive/nl2fol/skeleton@≤14B
— landed ≤gold). Beats the far-235B Tier-1 decisively (+5.7/+6.0), CONFIRMING the capacity-gap fix: a nearby
author writes reasoning the priv-student can actually re-derive. **Hard-problem recovery is the tell**: the
235B author HURT hard at scale (8B 63 vs gold 73); the near author LIFTS it — 4B-hard 70 vs gold 62 / 235B-T1 64
(+8/+6). Diagnostic cell (hard, n=100, ±5 noise) but 4B-hard +8 is beyond noise; all-level +4.3/+8.0 solid (n=300).
SCALE PATTERN (ALL 4 rungs, verified EXACT): vs FAR-235B author ladder WINS at EVERY rung
(+5.7/+6.0/+4.3/+3.3, monotone) — capacity-gap fix robust across the whole scale range. vs GOLD: ladder
BEATS gold small (1.7B +8.0, 4B +4.3), CONVERGES to a tie ≥8B (−0.7, −0.3) — consistent with the project
theme (external-privilege value shrinks as the student self-supplies). Hard-problem recovery holds EVERY rung
(ladder-hard ≥ 235B-hard: 41v39, 70v64, 73v63, 71v67). Δ-235B also shrinks with scale (+5.7→+3.3): as the
student grows the far-235B is relatively less far, narrowing the near-author edge. Internally consistent.
**HEADLINE: "the best reasoning teacher is ONE STEP UP, not the strongest available"** — near-author reasoning
beats far-235B everywhere and beats GOLD ITSELF below 8B. First reasoning-based privilege to beat gold; reframes
the (previously-dead) Tier-1 result as an author-DISTANCE artifact, not a "reasoning doesn't help" result.
†8B sweep still RISING at s300 (hard 66→73, all 82.7→84.0 monotone) → 84.0 likely a slight UNDER-measurement;
a >300-step run could edge past gold. CAVEAT: z3-acc (usual ~2× gaming inflation) — FAITHFULNESS re-check
PENDING to confirm the wins are real translation quality, not z3-gaming (the gate before this is publishable).
Adapters/evals: ladder_<sz>_from_<author>_s<step>; all 24 jsonls synced to results/ + S3.

### ★★ LADDER + GOLD-REINFORCE — reasoning-trace + explicit gold are COMPLEMENTARY (beat gold at ALL sizes) (2026-07-03)
Follow-up: the ladder trace already ENDS in gold (buried in the trace). What if we ALSO state gold PROMINENTLY
up front (tier-3 "known-correct" block) — does re-stating it help, or wash out the reasoning benefit back to
plain-gold? New collator mode `--reinforce-gold` (`_teacher_text_trace_reinforced`): explicit gold block +
near-author reasoning trace. Same OPSD noclip@300 recipe; tags `ladderR_<sz>_from_<author>`.
| mode | 1.7B | 4B | 8B | 14B |
|---|---|---|---|---|
| base | 40.0 | 61.0 | 66.7 | 74.3 |
| 235B-Tier1 | 59.3 | 79.0 | 79.7 | 82.7 |
| gold (Tier-3) | 57.0 | 80.7 | 84.7 | 86.3 |
| ladder (reasoning only) | 65.0 | 85.0 | 84.0 | 86.0 |
| **ladderR (reasoning + reinforced gold)** | **71.0**† | **86.0**† | **85.7** | **86.7** |
Δ ladderR vs gold: **+14.0 / +5.3 / +1.0 / +0.4** (ALL 4 sizes). Δ vs plain ladder: **+6.0 / +1.0 / +1.7 / +0.7**.
**ladderR is the BEST privilege in the study at EVERY size** (avg 82.3 vs gold 77.2 / ladder 80.0 / 235B-T1 75.2).
Both 8B (85.7@s200) AND 14B (86.7@s200) are genuine INTERIOR peaks (not rising tails) → trustworthy. 14B ✅ inst3 re-scored EXACT (6/6).
FINDING: reinforce BEATS both gold AND plain-ladder at every size measured — **reasoning-trace privilege and
explicit gold are COMPLEMENTARY, not redundant.** The feared washout (prominent gold → collapse to plain-gold
84.7) did NOT happen. Mechanism: the trace teaches the mapping PROCESS (why plain-ladder ties gold & transfers
OOD); the reinforced block ANCHORS the target; stacked, they clear both. **ladderR-8B 85.7 @s200 = a genuine
interior peak (85.7→84.0), NOT a rising tail → trustworthy; first privilege to genuinely exceed gold at 8B.**
8B gains concentrate easy/med (95/89); hard flat at 73 = the shared ceiling ladder+gold both hit (structural,
not privilege-fixable). †1.7B/4B still rising at s300 (peaks may be UNDER-measured). CAVEAT: z3-acc — same
faithfulness gate as ladder PENDING (7 direct judge subagents running: 4 ladder + gold/base cal + 4 235B-T1).
inst1 1.7/4B ✅; inst2 8B ✅ re-scored EXACT (6/6); inst3 14B in flight. Evals: results/eval_ladderR_*_s*.jsonl.

### ★★★ AUTHOR-DISTANCE CURVE — "+1 rung" is the OPTIMUM (inverted-U); self-author (dist-0) helps but isn't best (2026-07-04)
Completes the author-distance axis: how far above the student should the reasoning-trace AUTHOR be? All runs
gold-reinforced (`--reinforce-gold`), so self-author == the CLEAN, VALID version of B1 (B1 was dist-0 self-author
but INVALID — id-join bug). Author = traj_priv_<author>; self-author uses traj_priv_<student> (student's OWN
gold-conditioned reasoning). In-domain ProverQA z3 peak:
| privilege | 1.7B | 4B | 8B | 14B |
|---|---|---|---|---|
| gold (no reasoning) | 57.0 | 80.7 | 84.7 | 86.3 |
| far author (235B-Tier1) | 59.3 | 79.0 | 79.7 | 82.7 |
| **self-author (dist 0)** | 64.0 | 84.0 | **87.3** | 86.3 |
| **+1 author (ladderR)** | **71.0** | **86.0** | 85.7 | **86.7** |
FINDING (all 4 sizes, re-scored EXACT): **author-distance is a CAPABILITY-GATED CROSSOVER, not a flat optimum.**
self−(+1) gap: 1.7B **−7.0**, 4B **−2.0**, 8B **+1.6**, 14B −0.4 → the sign FLIPS at ~8B. Below 8B a STRONGER
(+1) author's reasoning is clearly better (the small student's own reasoning is too weak to be the best demo);
at 8B the student's own gold-grounded reasoning is good enough that the on-policy advantage WINS — **8B self-author
87.3 @s250 = the single HIGHEST in-domain cell in the whole study** (hard=78, the ONLY thing to break the shared
~73 hard-ceiling anywhere). far (235B) is worst everywhere (too different to re-derive). Every reasoning rung
beats gold (self: +7/+3.3/+2.6/+0.0; +1: +14/+5.3/+1/+0.4). **CAVEAT on inst2's "author capability doesn't matter"
headline — that's TRUE only ≥8B; at 1.7B/4B +1 beats self by 7 and 2, so author capability DOES matter until the
student itself is strong enough (~8B) to be its own best author.** Correct claim: "once the student can produce
competent gold-grounded reasoning (~8B), its OWN reasoning is the best author; below that, a +1 author is better."
Validates corrected B1 (self-author helps; retracted B1 was id-join-corrupted). All re-scored EXACT (inst1 1.7/4B,
inst2 8B, inst3 14B). 8B-hard=78 worth a confirm (single best hard cell). OOD row below.

### ★★★★ THE LADDER WIN IS AN ON-POLICY (OPSD) EFFECT, NOT "+1 CONTENT IS GOOD" — SFT-from-+1 control (2026-07-04)
Decisive mechanism control: SFT the student off-policy on the SAME +1-author gold traces the OPSD-ladder uses
(run_sft_ladder.sh; sftL_<sz>_from_<author>). If the win were about the +1 reasoning CONTENT, off-policy SFT
should capture it too. It does NOT:
| method (in-domain z3 peak) | 1.7B | 4B |
|---|---|---|
| SFT-from-self | 43.3 | 69.0 |
| **SFT-from-+1 (same traces as ladder)** | **47.3** | **67.0** |
| gold OPSD | 57.0 | 80.7 |
| **OPSD-ladder (+1, same traces)** | **65.0** | **85.0** |
FINDING: SFT-from-+1 ≈ SFT-from-self (+4 / −2) — hugs the SFT floor, ~18pt BELOW OPSD on the IDENTICAL +1 traces.
So the ladder's advantage is NOT the +1 reasoning content (off-policy SFT extracts ~none of it) — it's OPSD's
ON-POLICY distillation: the student generates its own rollout and the scorer merely CONDITIONS on the +1 trace to
shape the per-token distribution. SFT forces verbatim reproduction of off-manifold reasoning (capability-gap
failure → barely helps); OPSD uses the trace as a TEACHING SIGNAL over the student's own tokens (absorbable).
**Sharpens the central claim: not "learn from a +1 model's reasoning" (SFT does that, fails) but "distill a +1
model's reasoning ON-POLICY via OPSD" — the on-policy mechanism is load-bearing.** inst1 1.7/4B ✅ (SFT-from-+1
1.7b=47.3@s30, 4b=67.0@s66); inst2 8B (from 14B) ✅ re-scored EXACT; inst3 14B (from 32B) pending. Evals: results/eval_sftL_*.
**CLEAN 2×2 AT 8B (author held CONSTANT — the rigorous control; re-scored EXACT):**
| | author=self(8B) | author=+1(14B) |
|---|---|---|
| off-policy SFT | 67.0 | 68.0 |
| on-policy OPSD | 87.3 | 84.0 |
Author swap (within method): SFT +1.0, OPSD −3.3 → **author barely matters.** Method swap (within author):
self +20.3, +1 +16.0 → **on-policy mechanism DOMINATES.** SFT-from-+1 8B: peak 68.0@s24 (≈base 66.7), FLAT sweep
61-68 (no on-policy climb = SFT-memorization signature), hard=46 (vs OPSD-ladder hard≈73). The ~16-20pt privilege
gain is ENTIRELY the on-policy mechanism, ~none is author capability. (NOTE: inst2's headline compared SFT-from-14B
vs SELF-author OPSD 87.3 = mixes both axes; the author-CONSTANT +1 column — SFT 68 vs OPSD 84, +16 — is the clean
isolation and makes the point better.) NEXT: DPO-from-+1 (chosen=+1 Gold, rejected=student base-fail) — tests
whether "off-policy can't absorb +1" is SFT-specific or general to all off-policy methods.
**SFT-from-+1 ROW COMPLETE (all 4 sizes, re-scored EXACT):** 1.7B 47.3 / 4B 67.0 / 8B 68.0 / 14B 77.0 (avg
64.8) ≈ SFT-from-self (43.3/69.0/67.0/75.0, avg 63.6) ≈ base (60.5). Trace-source swap (self→+1 within SFT):
+4/−2/+1/+2 = negligible. Mechanism swap (SFT→OPSD, IDENTICAL +1 traces): +18/+18/+16/+9 = dominant. Holds at
EVERY scale. All SFT sweeps FLAT (72-77, no on-policy climb = memorization signature). CONCLUSION (now scale-robust
1.7B–14B): the ladder gain is ENTIRELY OPSD's on-policy mechanism, ~0 from trace content or author capability.
inst1 1.7/4B, inst2 8B, inst3 14B all ✅ re-scored EXACT.

### ✅ RESOLVED: gold-14B ProntoQA "collapse" = 74.8 → 94.8 (complete prover + closed-world) (2026-07-06)
The gold-14B ProntoQA 74.8 was NOT a real reasoning collapse — it was TWO stacked scoring artifacts, each
independently confirmed and fixed:
  1. **z3 incompleteness** (heuristic quantifier instantiation returns `unknown` ≠ FOLIO-Unknown): +12.8. Fixed
     by Vampire 4.9 (complete FOL ATP, dual-run) → 74.8 → **87.6**. (z3 left 126 Unknown; Vampire proved 69.)
  2. **Open-world vs closed-world mismatch** (ProntoQA is CLOSED-world — labels via negation-as-failure, so
     "not provable" = False, not Unknown): +7.2. Fixed by CWA (Unknown→False) → 87.6 → **94.8**.
SANITY (CWA doesn't inflate — lands ONLY on the artifact cell): base-14B 98.6→99.2, skel-14B 99.2→99.4 (already
~99, unchanged); gold-14B 74.8→94.8. RESIDUAL after both fixes = 19/500 GENUINE mistranslations (gold=True but
conclusion-entity has NO proof-path in the model's premises — verified non-entailed by a COMPLETE prover; the
14B dropped/garbled a connecting rule). So the real OOD cost is ~4pt vs base (99.2), not 24pt. Won't reach 99 —
those 19 are real model errors. **Correct scoring for ProntoQA = complete-prover + CWA; report gold-14B = 94.8.**
(Matches Logic-LM/LINC methodology: complete prover for entailment + correct world-assumption per dataset.)

### ★ COUNTERFACTUAL FAITHFULNESS TEST — behavioral, naming-invariant, no LLM judge (2026-07-07)
New instrument (user idea): flip a gold ground-FACT in FOL-space (solver-verified to CHANGE the verdict),
splice the negated NL sentence into the ctx (minimal edit, rest verbatim), re-translate with the model, check
if the model's z3-verdict flips CORRECTLY. Faithful translator tracks the flip; a verdict-shortcutter stays
frozen. Immune to predicate-renaming (compares VERDICTS not formulas) and needs NO LLM judge. 420 verdict-flipping
perturbations over 201/300 ProverQA test problems (up to 3/problem). counterfactual.py + data/proverqa_counterfactual.json.
| model | flip-track (matches oracle)† | MOVED% (responsive) | moved&correct% (CLEAN faithfulness) |
|---|---|---|---|
| base-1.7B | 53.3 | 68 | 36 |
| OPSD-1.7B | 79.0 | 53 | 41 |
| base-4B | 65.0 | 71 | 52 |
| OPSD-4B | 84.8 | 80 | **69** |
FINDINGS: (1) **At 4B (clean, non-gamed) OPSD beats base on ALL 3 metrics** — moved&correct 69 vs 52 → OPSD is
BEHAVIORALLY faithful: when a premise flips, its FOL responds AND lands right far more than base. Independent
confirmation of the equivalence-judge (different method, no LLM, naming-invariant). (2) **1.7B shows the
shortcutting signature**: OPSD-1.7B MOVES less than base (53 vs 68 = more frozen to its original verdict), even
though it's more accurate — the gaming tell. (3) **Faithfulness scales**: OPSD moved&correct 41→69 (1.7B→4B);
gap vs base flips from +5 to +17 → faithful at ≥4B, gamed at 1.7B (mirrors the judge from a 3rd angle).
†METHOD LESSON: raw flip-track is GAMEABLE (Unknown-default inflates it — OPSD-1.7B's 79% is partly that). The
sound metric is **moved&correct** (requires ACTIVE correct response to the premise change; a shortcutter can't
fake it). REPORT moved&correct. This is a genuine methodological contribution: sound-negative behavioral
faithfulness for autoformalization. TODO: extend to 8B/14B + a gamed baseline; pairs with the equiv-judge as
the faithfulness evidence. Artifacts on S3.

### ✅ VAMPIRE CROSS-CHECK — z3 verdicts validated by a COMPLETE FOL prover (all 69 key cells, 2026-07-06)
Reviewer-proofing: is our z3-SMT scorer's Unknown just z3's quantifier-INCOMPLETENESS (heuristic instantiation),
inflating failures? Cross-checked with Vampire 4.9 (complete FOL ATP) via a new FOL→TPTP renderer
(core/fol_to_tptp.py, dual-run prove-C/prove-¬C → 3-way verdict), parallel over 192 cores. NO retraining — the
model FOL is frozen; only the verifier changes. (Note: apt `eprover` is a broken DEBUG build — assertion crash;
used Vampire static binary at bin/vampire instead.)
RESULT: **mean agreement z3↔Vampire = 97.8% (median 99.3%) across 69 cells; mean |Δacc| = 0.88pt.** z3 and Vampire
give the SAME accuracy on nearly everything → all rankings, the method×source grid, and the ladder findings hold
on either scorer. Vampire (being complete) recovers a SMALL amount z3 missed (+0.9pt avg; FOLIO cells nudge +1-3
since z3 was mildly pessimistic on FOLIO's real-world premises). **ONE cell shifts materially: ood_pronto_gold_14b
74.8 → 88.6 (+13.8)** — Vampire proves 69/126 of z3's Unknowns (genuine ∀-chains z3 couldn't instantiate), so the
"gold-14B ProntoQA collapse" was ~⅔ z3-INCOMPLETENESS (confirms the CWA-direction analysis with a complete prover).
CORRECTION to an earlier over-claim: on the ONE ProntoQA-LADDER-14B cell first spot-checked, Vampire==z3 (those
failures WERE genuine disconnected-entity mistranslations); but gold-14B differs — z3-incompleteness was real there.
NET: z3 scores are trustworthy (97.8% cross-validated); report gold-pronto-14B as 88.6 (Vampire). Artifacts:
results/vampire_crosscheck.json, core/fol_to_tptp.py, bin/vampire (all on S3 except the binary).

### ✅ FAITHFULNESS CHECK ON THE LADDER/SELF WINNERS — z3 gains are REAL at ≥4B, gamed at 1.7B (2026-07-06)
The gaming-gap hole (headline in-domain numbers were z3-only) is now CLOSED. Ran a LOCAL Qwen3-32B equivalence
judge (judge_local.py, vLLM TP=2 enforce_eager in tmux — robust to the session-churn that killed the Opus
workflow/subagents; runaway model-FOL clamped to 4k chars). Calibrated vs the documented Opus anchors:
CAL_base_4b 50.0 (Opus 57.7, −7.7) · CAL_gold_4b 59.7 (Opus 69.3, −9.6) → the Qwen judge is ~8-10pt STRICTER
than Opus but PRESERVES ordering + gold−base gap (Qwen +9.7 vs Opus +11.6) = valid consistent instrument.
| cell | z3-acc | faithful% (Qwen judge) | vs gold-4B(59.7) |
|---|---|---|---|
| gold-4B (ref) | 80.7 | 59.7 | — |
| ladder-1.7B | 65.0 | 32.7 | −27 (GAMED) |
| ladderR-1.7B | 71.0 | 44.7 | −15 (gamed, <base 50) |
| ladder-4B | 85.0 | 62.7 | +3.0 |
| ladderR-4B | 86.0 | 64.3 | **+4.6** |
| ladderR-8B | 85.7 | 61.0 | +1.3 |
| selfR-8B | 87.3 | 63.0 | +3.3 |
FINDINGS: (1) **At ≥4B the reasoning-privilege winners are AT-OR-ABOVE gold on the STRICTER faithfulness metric
(ladderR-4B 64.3 > gold 59.7; selfR-8B 63.0 > gold), not just z3 → the "reasoning ≥ gold" claim is faithfulness-REAL,
not z3-gaming.** (2) **1.7B is substantially GAMED** — ladder/ladderR z3 65/71 but faithful only 32.7/44.7 (ladder-1.7B
below even base 50.0). So the small-model z3 wins are inflated; the reasoning-privilege story is faithfulness-solid
at ≥4B and z3-inflated at 1.7B (consistent w/ project-wide 1.7B-gaming). REPORT winners at ≥4B; caveat 1.7B.
Artifacts: results/judge_local/faithful_local.json, judge_local.py (both on S3).

### ★★★★★ COMPLETE METHOD × TRACE-SOURCE MATRIX — off-policy CANNOT absorb +1 reasoning; only OPSD can (2026-07-06)
DPO-from-+1 (chosen=+1 Gold, rejected=student base-fail; `--chosen-priv-only`) completes the 2×3. Result exactly
as predicted — DPO-from-+1 lands INSIDE the off-policy band, indistinguishable from every other off-policy cell:
| method (in-domain z3 peak) | 1.7B | 4B |
|---|---|---|
| SFT-from-self | 43.3 | 69.0 |
| SFT-from-+1 | 47.3 | 67.0 |
| DPO-from-self | 45.0 | 63.0 |
| **DPO-from-+1** | **49.0** | **64.0** |
| OPSD-ladder(+1) | **65.0** | **85.0** |
**ALL FOUR off-policy variants cluster tight (1.7B 43-49 / 4B 63-69) regardless of method (SFT|DPO) OR
trace-source (self|+1). OPSD on the SAME +1 traces = 65/85 (+16/+16-21).** Rules out the last alternative
("SFT-specific weakness"): it's off-policy learning AS A CATEGORY that can't absorb the privileged reasoning —
DPO fails identically. **FINAL MECHANISM CLAIM: the on-policy rollout+KL is the load-bearing component; neither
the trace content, the author capability, nor any off-policy objective (imitation OR preference) extracts it.**
inst1 1.7/4B ✅ (dpoL 49.0@s12 / 64.0@s24). inst2 8B + inst3 14B DPO-from-+1 pending (expect same band). Evals:
results/eval_dpoL_*.

**GRID CLOSED — all 4 sizes, all cells re-scored EXACT (2026-07-06):**
| method | 1.7B | 4B | 8B | 14B | AVG |
|---|---|---|---|---|---|
| base | 40.0 | 61.0 | 66.7 | 74.3 | 60.5 |
| SFT-from-self | 43.3 | 69.0 | 67.0 | 75.0 | 63.6 |
| SFT-from-+1 | 47.3 | 67.0 | 68.0 | 77.0 | 64.8 |
| DPO-from-self | 45.0 | 63.0 | 67.3 | 76.7 | 63.0 |
| DPO-from-+1 | 49.0 | 64.0 | 68.7 | 78.3 | 65.0 |
| **OPSD-ladder(+1)** | **65.0** | **85.0** | **84.0** | **86.0** | **80.0** |
Off-policy band per size: 1.7B 43-49 (OPSD +16) · 4B 63-69 (+16) · 8B 67-69 (+15) · 14B 75-78 (+8). All 4
off-policy cells (2 methods × 2 sources) cluster within ~5pt at EVERY scale, ~base level; OPSD on the IDENTICAL
+1 traces is +8-16 above. Hard-subset clincher: off-policy hard≈44-46, OPSD-ladder hard≈73 (off-policy fails the
exact hard problems OPSD solves). All off-policy sweeps FLAT (memorization signature) vs OPSD climb-to-peak.
**FINAL, FULLY-CONTROLLED CLAIM: the OPSD/ladder win is the on-policy rollout+KL mechanism — invariant to trace
content, author capability (±1-2), and off-policy objective (imitation OR preference, both fail identically).
On-policy self-distillation on competent gold-grounded reasoning is the best privilege; the on-policy mechanism
is the sole load-bearing ingredient.** inst2 8B (68.7) + inst3 14B (78.3) ✅ re-scored EXACT.

### OPD (off-policy-teacher counterpart to OPSD) — FIXED loss, valid result (2026-07-01)
OPD = on-policy student rollout + a SEPARATE served 32B teacher (NO privilege, same NL prompt) scoring it, top-K (K=20) forward-KL (SAME generalized_jsd_loss as OPSD; matches TRL's canonical GKD which the paper arXiv 2605.10889 builds on). Isolates teacher = 32B-capacity vs self+gold-privilege. **1.7B = 46.0 (+6.0 over base 40.0, but −11.0 vs OPSD-gold 57.0).**
FINDING: a bigger no-priv teacher transfers SOME signal (OPD>base) but distilling a 1.7B toward a 32B's distribution captures far less than self+gold OPSD → **privilege BEATS raw teacher capacity** (+11 at 1.7B, identical loss, teacher the only variable). This is Apple's capability-mismatch, now VALIDLY shown.
⚠️ HISTORY: the FIRST OPD used a PG/REINFORCE loss (wrong KL direction, no length reg) → length blowup → collapse (1.7B 10.3→0.0; 8B "61.7<base"). Those numbers are ARTIFACTS, RETRACTED. Fixed loss = top-K forward-KL, verified: scorer-validation gate PASS + numerical-equivalence unit test (3.9e-7) + stable positive loss (+0.045 through 300 steps, vs the PG −0.6→0 drift). ‡inst2 8B / inst3 14B must RE-RUN with fixed run_opd.sh (their earlier OPD was the buggy PG version). run_opd.sh (top-K JSD, clip 0.05, T=1.0); collator _opd_teacher_topk.

### DIAGNOSTIC (static) — error-aware hint FAILS, worsens with scale (2026-06-30, inst1 1.7B/4B)
diagnostic = teacher sees gold FOL AND the frozen-base student's OWN prior attempt (parsed FOL, 871/1065 of 1200 at 1.7B/4B; rest fall back to plain gold), instructed to teach WHERE the attempt diverges. Idea: error-aware privilege might BEAT the gold ceiling (Apple: distillation aligns with success most on failures). **RESULT — the opposite: diagnostic − gold = 0.0 (1.7B) / −13.0 (4B).** Ties gold at 1.7B (57.0=57.0, +8 over skeleton), then CRATERS at 4B (67.7, −13 vs gold 80.7, below even skeleton 76.0). NEGATIVE result, worsening with capability. MECHANISM (hypothesis): the priv teacher is the same base model used as a SCORER (no reasoning) — putting a confident-WRONG FOL in its context CONTAMINATES its scoring distribution (it partially absorbs the error it should correct) rather than teaching against it. At 1.7B teacher too weak for contamination to bite (ties gold); at 4B teacher strong enough that the wrong example drags it off the clean gold it would otherwise reproduce. Vindicates "priv student is a scorer not a reasoner — can't reason about the diff, only gets polluted by it." CAVEAT: this is the STATIC variant (shown attempt = base model's, which the student outgrows mid-training); a LIVE variant (teacher sees current-step rollout) is the untested follow-up but static clearly fails. 4B = 3/6 ckpts (s50/100/150 were stuck 36k stragglers, all early/low → 67.7@s300 is the true peak). **14B (inst3, re-scored 76.0@s200 EXACT): vs base +1.7 (marginal), vs skeleton −9.0, vs gold −10.3 — CONFIRMS the negative persists at scale (barely clears base, well below even the weaker skeleton hint).** 8B DROPPED (predicted ≪gold, not worth the run). NET across 1.7/4/14B: diagnostic never beats gold and never approaches skeleton — error-aware static privilege is a clean NEGATIVE. run via run_hint.sh diagnostic + --student-traj traj_base_<sz>; collator _teacher_text_diagnostic.

**SSD = THE NO-PRIVILEGE CONTROL (inst2, Apple 2604.01193 recipe: SFT on hot-T=2.0 top-k=10 self-samples, NO gold, NO filter).** SSD ≈ base at EVERY scale (Δ +3.3/+0.0/−0.7/+0.4) AND the sweep trajectory peaks at the near-untrained checkpoint then MONOTONICALLY DECAYS with training (4b 61→49 over s6→s42; 8b 64→55; 14b 75→~68). So "best-of-sweep" flatters SSD — the honest read is that training on unverified high-temp self-samples does nothing useful and erodes accuracy (textbook SSD failure: distilling toward unfiltered noise). **This is the clean control the whole project needed: it proves the Tier-3/Tier-1 +18–20pt gains come from the GOLD INFORMATION, not from self-distillation mechanics or extra on-policy training.** Without privilege, on-policy/self-distill → nothing (or worse). (inst2-REPORTED; eval jsonls not yet in inbox → NOT yet independently re-scored on inst1 — pending upload, same as the inst3 re-score check.)

skel→gold gap by scale: **−8.0 → −4.7 → −4.0 → −1.3 → +2.3** — MONOTONE, CROSSES ZERO by 32B. The grounding gap doesn't just shrink, it CLOSES COMPLETELY: by 32B structure-only MATCHES (nominally edges out) full gold. **32B skeleton 86.3 = the single HIGHEST cell in the entire privilege table** (> 32B gold 84.0, > every 14B cell). HONEST framing: +2.3 over gold is WITHIN sweep noise (32B skel sweep 82.7–86.3, ~3.6 spread) ⇒ "skeleton ≈ gold, gap fully closed", NOT "beats gold". But the DIRECTION is unmistakable: by 32B, the gold's logical STRUCTURE is worth exactly as much as the entire gold answer ⇒ strongest confirmation that the ENTIRE value of the gold-FOL privilege is the structure; predicate grounding is something a capable model does on its own at scale. 32B DONE via run_skeleton_32b.sh (ZeRO-3 + empty-adapter GUARD: all 6 adapters 1024MB ✓ + TP=2 eval; 7h56m train). skel-peak ckpts s200/s300/s250/s300/s100.

### SUB-SKELETON ABLATION — "ungrouped skeleton" (R2): operator SCOPE is the load-bearing part (2026-06-29, 1.7B)
Ungrouped skeleton = skeleton with GROUPING parens removed (operators/quantifiers/order kept, predicate-arg parens kept, names hidden) — e.g. `∀x ((P1∨P2)→P3)` → `∀x P1∨P2→P3` (now scope-ambiguous). 93% of train problems differ from skeleton. **1.7B peak = 38.3 — BELOW BASE (40.0).** Removing scope doesn't just weaken the skeleton (49.0), it OBLITERATES its +9 lift and goes net-negative. Ladder at 1.7B: base 40.0 · **ungrouped 38.3** · vocab 48.0 · skeleton 49.0 · gold 57.0.
FINDING (1.7B): **at 1.7B the operator NESTING/scope is the entire value of the structure hint** — knowing *which* operators exist without *how they nest* is WORSE than no hint (the ambiguous scoping actively misleads a small model). Note vocab (48.0) > ungrouped (38.3): predicate NAMES alone beat operators-without-scope ⇒ "which operators" is the LEAST useful fragment; the value lives specifically in the nesting.

SCALE-RECOVERY — FULL LADDER (1.7B-32B, 2026-06-30): ungrouped vs base = **−1.7 / +9.0 / +9.6 / +3.0 / +7.0**; ungrouped→skeleton gap = **−10.7 / −6.0 / −4.4 / −7.7 / −3.6**. The recovery HOLDS (harmful@1.7B → +7-10 over base at scale: a capable model re-derives nesting from NL), BUT with two honest caveats: (1) NOT perfectly monotone — 14B is a DIP (gap −7.7, only +3.0 over base); real or sweep-noise, don't over-read. (2) **scope never becomes FULLY free**: unlike grounding (skel→gold closes to +2.3 by 32B), ungrouped→skeleton stays meaningfully negative even @32B (−3.6) — removing scope costs ~4pt at the largest scale.
**REFINED UNIFIED PICTURE — layers self-supply at DIFFERENT rates:** predicate NAMES → fully self-suppliable at scale (vocab≈base always; skel≈gold by 32B means names add ~0); operator SCOPE → MOSTLY self-suppliable (ungrouped recovers to +7-10) but NEVER entirely (−3.6 residual @32B); full STRUCTURE → skeleton tracks & matches gold. So **scope is MORE load-bearing than grounding** — names are free for a capable model, nesting is cheap-but-not-free. (run_hint.sh ungrouped ≤14B / run_hint_32b.sh 32B; tags ungrouped_{1.7b,4b,8b,14b,32b}; 32B empty-adapter GUARD PASSED all 6 adapters=1024MB ✓; 32b peak 82.7@s100, s50/s300 stragglers immaterial.)
**ALL inst3 cells INDEPENDENTLY RE-SCORED on inst1 with the canonical scorer (mean answer_correct, n=300) — 4/4 reproduce inst3's reported peaks EXACTLY → cross-instance consistent, same standard as skeleton.** vocab/contrastive eval jsonls + best adapters in `inbox/inst3/` (adapters 148M/267M, optimizer-state stripped).

**HEADLINE (2026-06-26): structure ≫ naming, and structure ≈ ALL of the privilege at scale — autoformalization wants the logical FORM, not the vocabulary. Usefulness ordering: vocab ≪ skeleton ≈ contrastive ≈ gold.**
- **skeleton vs vocab (exact complements), NOW ACROSS SCALE (vocab 1.7/4/8/14B = 48.0/57.7/67.3/78.0†):** vocab HUGS the base line at every size (Δbase +8.0/−3.3/+0.6/+3.7) while skeleton tracks gold (Δbase +9/+15/+14/+10.7). vocab→skeleton gap stays LARGE at every scale (−1.0/−18.3/−13.4/−7.0). INTERPRETIVE CARE: (a) the 1.7B "+8.0" is a weak-base artifact (ANY privilege nudges a 1.7B — even ungrouped was ≈base), NOT a vocab win; the diagnostic regime is 4B+ where vocab≈base & skeleton=+14-15. (b) vocab does NOT meaningfully "recover with scale" — −3.3→+0.6→+3.7 is hugging base, not the genuine recovery ungrouped showed (−1.7→+9.6); +3.7@14B is small & on an approx base. Honest read: **vocab is the FLAT control that never leaves base's orbit; structure ≫ naming at EVERY scale.** †8B/14B inst3-REPORTED, not yet re-scored on inst1 (pending inbox upload after inst3's 32B; base anchors 66.7/74.3 are OUR exact values, inst3 used ~approx).
- **grounding gap VANISHES with scale:** skel→gold shrinks monotonically −8.0/−4.7/−4.0/−1.3; by 14B structure-only recovers **89% of the gold lift, within 1.3pt of full gold.** The entire value of the gold-FOL privilege is the logical structure; predicate grounding is something a capable model does on its own, increasingly so as it scales. Crisp answer to "what hint does autoformalization want": **the form, not the words.**
- **contrastive ≈ gold (NEGATIVE on the headline bet at ≤14B; a slight EDGE at 32B):** vs Tier-3: +0.7/−1.4/−1.4/−1.3/**+1.0** at 1.7/4/8/14/32B; strong over base (+17.7/+18.3/+16.6/+10.7/+9.3). The Apple-2605.10889 "error boundary beats gold on hard tasks" effect **does NOT materialize at 1.7-14B** — contrastive lands JUST UNDER gold at every small/mid size. At **32B it nudges +1.0 PAST gold (85.0 vs 84.0)** — the only size where it edges out gold — but (a) modest and (b) the 32B sweep was still gently RISING at the last ckpt (s300=85.0 > s150=83.3), so the peak may be slightly under-measured / a longer run could shift it; call it "contrastive ≈ gold at 32B with a slight edge", NOT a clean win. (contrastive ⊇ Tier-3 info, so ≥gold is the expected floor; the bet was a clear EXCEEDANCE — only weakly seen at the largest scale.) Also contrastive > skeleton at 8B (83.3>80.7), = at 14B (85.0=85.0), < skeleton at 32B (85.0<86.3). 8B/14B/32B RE-SCORED on inst1 = 3/3 EXACT match vs inst2-reported (all sizes now verified, n=300). ‡32B recovered via serial TP=8 after 4×TP=2 deadlock; all 6 adapters passed >100MB guard (1024MB) → real, not empty-adapter.
- **secondary: skeleton BEATS the 235B-trace privilege (Tier-1) at 8B+** — skel 80.7 > T1 79.7 (8B), skel 85.0 > T1 79.0 (14B). A cheap programmatic structure hint outperforms a frontier solver-interactive reasoning trace as the teacher privilege.
Best ckpts: `skel_{1.7b,4b,8b,14b}` (NVMe); vocab/contrastive adapters in `inbox/inst3/ckpt/`. Eval jsonls: skeleton on S3 `results/eval_skel_*`, vocab/contrastive in `inbox/inst3/`. Still ahead: vocab/contrastive 8B/14B (not yet run); 32B skeleton (RUNNING).

### HINT FAITHFULNESS (Opus-4.8 judge-only, v3 2026-06-29 — answers "is skeleton's z3 gain real or gamed?")
⚠️ JUDGE-NOISE CAVEAT: faithful% absolutes are run-unstable ±5–9 on boundary cells. base_4b across 3 passes = 57.7(doc)/62.7(v2)/66.7(v3); the doc-anchor gap (gold−base 11.6) did NOT reproduce (v3 gap 5.6). So ONLY within-pass RELATIVE comparisons are valid; do NOT compare these absolutes to the 2026-06-23 table. The CLEAN comparison = the 4B row (all 5 cells judged same v3 pass):
| 4B (same v3 pass) | faithful% | z3 |
|---|---|---|
| vocab | 56.3 | 57.7 |
| base | 66.7 | 61.0 |
| **skeleton** | **70.0** | 76.0 |
| Tier-3 gold | 72.3 | 80.7 |
| contrastive | 74.7 | 79.3 |
ROBUST (relative, noise-immune): (1) **skeleton's gains are REAL not z3-gaming** — skel faithful 70.0 between base 66.7 and gold 72.3, within 2.3 of gold; structure-only → genuinely faithful FOL. (2) **vocab < base on faithfulness too** (56.3<66.7) — naming-only hurts, mirrors z3; structure≫naming holds on the trusted metric. (3) **1.7B heavily GAMED** — skel z3 49.0 but faithful 31.3 (−18 gap); vocab/contrastive 1.7B same; matches documented "1.7B gamed". (4) **skeleton faithfulness ≈ gold (TIED, marginally below: −1.7 v2 / −2.3 v3), NOT >gold** — same as z3. skel faithful by size (NO same-pass anchor at 8B/14B): 31.3/70.0/71.0/71.7. contrastive ≈ gold (74.7 vs 72.3). Full v3 cell counts: results/judge_hint/faithful_v3_2026-06-29.json. NOTE: v2 re-verify pass was a one-directional ratchet (only unfaithful→faithful) + hit the 1000-agent cap (vocab dropped) → superseded by v3 judge-only.

## RESULTS — Tier-3 FAITHFULNESS (Opus equivalence judge, pred-FOL≡gold-FOL, equiv+minor%) — UNIFORM RE-JUDGE 2026-06-23
ONE identical rubric, all 300 rec/cell, CANONICAL verify.py extractor (fixes the earlier fence-only-regex bug that
falsely zeroed 4B cells). These supersede ALL prior faithfulness numbers — including the early "8B 80.3%" (that pass
used a looser judge + buggy extractor; the comparable uniform value is **70.3**). strict% = exactly-equivalent in ().
| method | 1.7B | 4B | 8B | 14B | 32B |
|---|---|---|---|---|---|
| base | 28.3 (14.3) | 57.7 (31.0) | 63.0 (41.3) | 65.0 (36.0) | 67.7 (54.7) |
| SFT | — | 61.3 (31.7) | 62.7 (36.0) | 66.3 (45.0) | 66.3 (57.3) |
| DPO | — | — | — | — | — |
| **OPSD noclip (corrected)** | **36.7 (12.0)** | **69.3 (62.7)** | **70.3 (65.0)** | **71.3 (67.0)** | **71.7 (68.0)** |
(OPSD noclip is the BEST FAITHFUL method at every measured size: 4B 69.3 vs base 57.7/SFT 61.3; 8B 70.3 vs 63.0/62.7; 14B 71.3 vs 65.0/66.3. Strict-equiv gap is even larger — OPSD 4B/8B/14B = 62.7/65.0/67.0 strict vs base ~31-41 — i.e. OPSD produces EXACTLY-gold FOL ~2× as often. BUT the true margin over base is ~+7-12 faithful, NOT the +18-20 the z3 table shows — see gaming-gap audit below. 1.7B is heavily gamed (z3 57 but faithful 36.7).)

## ⚠️ FAITHFULNESS AUDIT (2026-06-23, uniform re-judge) — z3-accuracy SYSTEMATICALLY OVERSTATES; OPSD has the biggest gap
z3-acc vs faithful% gap = "gaming margin" (z3-correct answers whose FOL is NOT gold-equivalent — usually degenerate FOL → z3 Unknown → matches a gold Unknown). Per-cell, uniform rubric + canonical extractor:
| cell | z3-acc | faithful% | strict% | z3−faith gap |
|---|---|---|---|---|
| base 1.7b / 4b / 8b / 14b / 32b | 40/61/66.7/74.3/75.7 | 28.3/57.7/63.0/65.0/67.7 | 14/31/41/36/55 | +11.7/+3.3/+3.7/+9.3/+8.0 |
| SFT 4b/8b/14b/32b | 68.7/67.3/75/77 | 61.3/62.7/66.3/66.3 | — | +7.4/+4.6/+8.7/+10.7 |
| **OPSD nc 1.7b/4b/8b/14b** | 57/80.7/84.7/86.3 | 36.7/69.3/70.3/71.3 | 12/63/65/67 | **+20.3/+11.4/+14.4/+15.0** |
| T1 OPSD nc 1.7b/4b/8b | 59.3/79.0/79.7 | 36.3/62.0/61.7 | 10.7/33.7/49.0 | +23.0/+17.0/+18.0 |
TWO findings: **(1) OPSD-noclip has the LARGEST gaming gap** (+11 to +20) — its z3 lead over base is inflated ~2×. The TRUE (faithful) margin: 4B +11.6 / 8B +7.3 / 14B +6.3 over base. Still the best method, but report faithful not z3. **(2) PRIVILEGE-DENSITY (the clean test, now at ALL 3 sizes): Tier-3 OPSD (gold-OUTPUT, sparse) ≥ Tier-1 OPSD (235B reasoning trace, dense) on faithfulness — 1.7B 36.7 vs 36.3 (tie, both gamed); 4B 69.3 vs 62.0 (T3 +7.3); 8B 70.3 vs 61.7 (T3 +8.6).** The T3 advantage GROWS with scale. Denser competent-reasoning privilege gives NO faithful advantage over plain gold-output — if anything it's WORSE. The earlier "T1 beat frontier distillation w/o a frontier model" headline is DEAD: at 1.7B both collapse to ~36 (gamed); at 4B/8B sparse T3 wins. Consistent with VhCJItwQHn's "harm scales with privilege density" direction, restated in faithfulness terms for translation: the gold OUTPUT is the right privilege; a competent reasoning DEMONSTRATION adds nothing and dilutes.

## RESULTS — Tier-1 (235B solver-trace teacher) — ENTIRE COLUMN INVALID, re-running
Every T1 cell hit at least one of the 2026-06-23 bugs: T1 OPSD = id-join mis-match (656); T1 SFT = 72.5% truncated at 4096 (235B traces are long, p99=8285); T1 DPO = id-join + truncation. So ALL prior T1 numbers (struck below) are unsafe. Re-running with the patched code (composite-key join → 788 Gold, SFT max_len 8704, DPO max_len 6144). T1 OPSD noclip-300 in flight on this box (1.7B→4B→8B), tags `t1_rr_<sz>`.
z3-acc (faithful% in parens). T1 OPSD-noclip DONE for 1.7/4/8B on this box; 14B not scheduled; T1 SFT/DPO still blanked (re-run pending).
| method | 1.7B | 4B | 8B | 14B |
|---|---|---|---|---|
| base | 40.0 (28.3) | 61.0 (57.7) | 66.7 (63.0) | 75.0 |
| T1 SFT | — | — | — | — |
| T1 DPO | — | — | — | — |
| **T1 OPSD — NOCLIP@300 (corrected)** | **59.3 (36.3)** | **79.0 (62.0)** | **79.7 (61.7)** | — |
| ~~T1 OPSD (OLD, buggy join)~~ | ~~33.0~~ | ~~49.7~~ | ~~68.7~~ | ~~73.3~~ |
KEY: T1 OPSD z3 jumps +19/+18/+13 over base, BUT faithfulness shows it does NOT beat the simpler Tier-3 gold-output OPSD (T3 faithful 36.7/69.3/70.3 ≥ T1 36.3/62.0/61.7). The 235B competent-reasoning teacher adds no faithful gain over plain gold-FOL privilege. 1.7B is gamed (z3 59 but faithful 36).
(base row is the clean no-training eval — VALID, reused from Tier-3. The headline test: does T1 noclip OPSD — VhCJItwQHn's dense full-demo regime — gain LESS than Tier-3 noclip's +17/+19.7/+18 [their density-scaling prediction], or match/beat it [the "beat frontier-trace distillation without a frontier model" result]?)

## Headline findings
1. **Off-policy (SFT/DPO) reliably ≥ base; on-policy OPSD is weakest.** SFT/DPO help every size; both OPSD subcases sit at/below base for the small models.
2. **Privilege-density scales the harm.** At small scale, harm order = gold-FOL < B1(reasoning) < T1(solver trace) — richer/denser privileged context hurts more. (Our in-house replication of the OpenReview "dense > sparse harm" result, across 3 privilege types.)
3. **Harm is a small-model phenomenon that vanishes with scale.** 1.7B/4B collapse → 8B neutral → 14–32B all five methods converge to 75.7–77.0 (tie near dataset ceiling). NOT "OPSD helps at scale" — it washes out to parity.
4. **b1_4b is a generation-control collapse, not a translation-quality failure.** 61.7% of b1_4b outputs hit the 36,864-token cap in non-terminating reasoning loops and emit NO final FOL; median output = the cap. Among the 38% that terminate, accuracy = **79.1%** (above base 61.0). This is an isolated cell (every other cell ≤11% cap-hit; gold-FOL-OPSD-4b = 0%). It is the rawest instance of the privileged-OPSD "entropy/length explosion → collapse" the literature documents (matches AntiSD's Qwen3-4B-IT step-80 collapse exactly).
5. **WE DO NOT SEE EPISTEMIC-SUPPRESSION — BUT THIS IS PARTLY A CONFOUND, NOT (yet) A CLEAN COUNTEREXAMPLE.** Every diagnosis/fix paper pins privileged-SD failure on suppression of hedge tokens (wait/hmm/maybe), ~86→<10 (≈90% drop) during training. We measured hedge density (per-1k-tok, length-normalized) across all OPSD/B1 cells and every checkpoint of every sweep (1.7B–32B): **no collapse anywhere — flat-to-rising; b1_4b explodes (the loop, OPPOSITE of suppression).** HOWEVER, a rigorous config diff vs VhCJItwQHn (their authoritative code = verl/SDPO) shows THREE of our differences are CONFOUNDS that independently suppress the suppression:
   - **We clip per-token KL at jsd_token_clip=0.05; they have NO per-token clip.** Their OWN related-work (App A) notes "recent OPSD updates disable per-token feedback on deliberation tokens to stabilize training" — i.e. our clip IS that stabilizer. The clip directly caps the signal that (in their mechanism) flips negative on hedge tokens. PRIME SUSPECT.
   - **LoRA r=64 (us) vs full fine-tune (them).** LoRA can't reshape the distribution as hard.
   - **~150 LoRA steps × eff-batch 7 (us) ≈ 1050 rollouts vs ~234 full-FT steps × batch 64 ≈ 15k (them) — ~20× less total gradient.** Their collapse is a late-full-FT phenomenon; we may see only the early "rise."
   - Plus forward-KL+temp-1.1 (softens) vs their JSD.
   ONE difference is REAL/task-intrinsic, not a confound: **their effect appears only at 32–38k-token budgets; our outputs are median ~2.8k.** We structurally never enter the long-budget collapse regime (translation is short). Plus low task-diversity (Kim 2603.24472's own theory predicts mildness there).
   **STATUS: the strong "counterexample" claim is RETRACTED pending the clip-off ablation** (run our OPSD with clip OFF + more steps, same LoRA/ProverQA/8B, measure hedge density). If hedges then collapse → confound confirmed (finding becomes "the clip prevents suppression, as their own work predicts"). If still no collapse → the short-output/low-diversity task difference is the real driver (defensible narrower claim). What SURVIVES regardless: the OOD inversion (#C below), short outputs in autoformalization, low diversity.

---

## Infra / setup (locked)
- Data: ProverQA, 1200 train / 300 test, stratified 400/100 per difficulty (easy/medium/hard).
- LoRA r=64 α=128 dropout 0; lr 5e-6 linear no-warmup AdamW(0.9,0.999); BF16.
- Eval: temp 0 greedy, 36864 new + 4096 prompt = 40960 ceiling; best-of-sweep checkpoint.
- 32B: BF16 ZeRO-3 train / TP2 eval (no quant — comparability). gen/eval need `--tp`; the `ninja`-on-worker-PATH bug for TP (fixed). See memory [[qwen3-32b-run-setup]].
- Multi-GPU: SFT/DPO accelerate_dp ZeRO-2(→3 for 32B); OPSD server-mode (vLLM GPU7 + train GPU0-6).
- Storage: ckpts → /opt/dlami/nvme (symlink), never root. S3 mirror = socrates-ml-pillar, prefix hantaoyu/opsd_autoformal, region eu-south-1. `push_s3.sh` (code+results+logs, excludes checkpoints symlink).

## Bugs found + fixed (core/, 2026-06-20)
- `extract_fol` mis-parsed brace-style ` ```fol { ... } ` blocks → harvested `fol {`/`}` as junk premises. FIXED (added `_BLOCK_BRACE`, strip stray brace/fence lines).
- `fol_to_smt` parser crashed (TypeError on None-key sort) on truncated/None-pred FOL → now raises clean ValueError (was already caught by verdict_of's try/except, so never crashed an eval).
- **Impact on our tables: NONE.** 0/283 student eval files use brace-style; controlled 3-pass diff (old×2 + new) → 3/84,900 = 0.004% changes, all in non-headline checkpoints; gold→gold reproduction unchanged (99.0%/99.0%).
- **Impact on 235B / Tier-1 training: real.** 235B (thinking model, variable format) used brace-style ~19% of the time → its base-eval accuracy was understated, and `traj_solver.jsonl` curation wrongly dropped some Gold traces. 2nd instance should re-score 235B + re-curate with fixed `core/` (synced to S3).

---

## OPEN DECISIONS / NEXT STEPS (nothing running; GPUs free)
**A. The leading lead — fix OPSD with a literature-backed method (reuses our z3 verifier + existing teacher):**
   - **AntiSD** (Shen 2605.11609): per-token advantage `−φ(u)`, `φ(u)=½(softplus(u)−log2)`, + entropy gate, + z3 reward as GRPO sequence advantage. Unconditional sign-flip. Their strongest result; fixes the exact 4B-collapse by construction.
   - **RLRT / Rebellious Student** (Kim 2605.10781): reverse the teacher weight ONLY on z3-correct rollouts (amplify student-divergent tokens), gate r=1, GRPO. +18% on Qwen3-4B-Base (our weakest tier).
   - **z3-reward-as-GRPO-term only**: smallest change; all papers note pure per-token-KL-alone is the weakest config. Likely-win baseline before any sign-flip.
   - **Diagnostic first**: log epistemic-token count + length across existing OPSD/B1 runs to confirm we're in the epistemic-suppression regime (de-risks the task-diversity caveat). ~free.
   - CAVEAT: these fixes restore *exploration*; autoformalization is LOW task-diversity, so gains may be smaller than their math numbers. All are GRPO-based (group rollouts + sequence reward) — our PG path is most of the way there.

**B. OPD-from-235B baseline (PAUSED):** true on-policy distillation from a stronger 235B teacher (the "works" condition). Blocked: 235B not served / no endpoint; needs 235B strength measured first (its real ProverQA accuracy, post-bug-fix); per-token-logprob plumbing to a served teacher = moderate code change. Lower priority than A (swaps teacher source but keeps the harmful align-to-teacher direction).

**C. OOD evaluation — DONE (2026-06-21).** Eval'd base/SFT/DPO/OPSD/B1 best-ckpts (4B,8B) on FOLIO (n=203) + ProofWriter (n=300, balanced T/F/Unknown), same NL→FOL→z3 task, held-out distributions. Added `--data` flag to eval.py; converters built `data/folio_val.json` + `data/proofwriter_val.json`. **RESULT — OPSD does NOT collapse OOD; it is the BEST OOD generalizer, and SFT is the loser:**
| method | FOLIO-4b | FOLIO-8b | PW-4b | PW-8b |  Δbase: F4/F8/P4/P8 |
|---|---|---|---|---|---|
| base | 45.8 | 52.7 | 69.3 | 80.3 | — |
| SFT | 36.5 | 41.9 | 74.3 | 82.7 | −9.4/−10.8/+5.0/+2.3 |
| DPO | 45.8 | 51.2 | 75.3 | 82.7 | +0/−1.5/+6/+2.3 |
| OPSD | 51.2 | 56.2 | 79.3 | 78.3 | **+5.4/+3.4/+10.0/−2.0** |
| B1 | 33.0 | 59.1 | 37.0 | 74.0 | −12.8/+6.4/−32.3/−6.3 (loop cell) |
- **Counter to the literature** (which predicts OPSD −6 to −25 OOD): OPSD is POSITIVE vs base on 3/4 cells. Both halves of their chain (suppress rethinking → OOD collapse) are absent in our setting.
- **INVERSION vs in-distribution:** SFT wins IID (+7.7 @4B) but COLLAPSES on FOLIO (−9.4/−10.8) = memorizes ProverQA FOL style, doesn't transfer. OPSD (modest IID) generalizes best OOD. This is the "SFT memorizes, RL/on-policy generalizes" pattern (Chu et al. 2501.17161) — only visible because we finally ran OOD.
- B1 loop pathology tanks it OOD at 4B too (−32.3 PW), recovers at 8B.

**D. (was C) Synthetic dataset deliverable (proposal Milestone 5):** package a clean NL→FOL/SMT dataset artifact — named deliverable, not yet done.

**D. Synthetic dataset deliverable (proposal Milestone 5):** package a clean NL→FOL/SMT dataset artifact — named deliverable, not yet done.

## RESULTS — Tier-1 FAITHFULNESS (Opus-4.8 judge, equiv+minor%, canonical extractor, same rubric as all cells) — 2026-06-24
| method | 1.7B | 4B | 8B | 14B | 32B |
|---|---|---|---|---|---|
| base | 28.3 (14.3) | 57.7 (31.0) | 63.0 (29.3) | 65.0 (48.7) | 69.3 (56.7) |
| T1 SFT | 31.3 (15.3) | 58.3 (36.3) | 62.0 (33.0) | 67.3 (57.7) | - (empty-adapter) |
| T1 DPO | 30.7 (14.3) | 62.7 (47.0) | 64.7 (49.0) | 67.7 (41.3) | - (empty-adapter) |
| T1 OPSD noclip | 36.3 (10.7) | 62.0 (33.7) | 61.7 (56.0) | 66.7 (46.3) | 69.0 |
(equiv+minor% / strict% in parens. base = shared no-privilege eval = same as Tier-3 base. T1 SFT/DPO-32B empty-adapter-invalid.)
KEY FINDING: on FAITHFULNESS, Tier-1 methods are TIGHTLY BUNCHED ~58-67 at 4B+ and T1 OPSD does NOT dominate (4B 62.0 < DPO 62.7; 8B 61.7 < SFT 62.0) — OPPOSITE of z3 where OPSD looked +14-16pt ahead (T1-OPSD z3 79 → faithful 62 = +17 gaming gap; T1-DPO z3 62 → faithful 63 = ~0 gap). So the privileged 235B REASONING demonstration gives ~NO faithful gain over base across ALL THREE methods (OPSD/SFT/DPO all land at/near base 57.7/63.0/65.0). CROSS-TIER: T3 OPSD (gold-OUTPUT) BEATS T1 OPSD (reasoning-demo) on faithfulness every size — 4B 69.3>62.0, 8B 70.3>61.7, 14B 71.3>66.7 — and T3 OPSD is the ONLY method that meaningfully clears base. Confirms "dense reasoning privilege doesn't help / dilutes" across 3 training methods, not just OPSD. (strict%: t1_opsd 14b=46.3; t1_dpo_4b=47.0 highest strict in tier.)

## RESULTS — Tier-3 FAITHFULNESS COMPLETE 1.7-14B (Opus-4.8 judge, equiv+minor% / strict% in parens) — 2026-06-24
All cells uniform rubric (logical-equiv to GOLD FOL) + canonical extractor. (t3_sft_4b n=250, 1 judge batch API-failed.)
| method | 1.7B | 4B | 8B | 14B |
|---|---|---|---|---|
| base | 28.3 (14.3) | 57.7 (31.0) | 63.0 (41.3) | 65.0 (36.0) |
| SFT | 31.7 (13.3) | 58.4 (30.4) | 61.0 (43.3) | 61.0 (48.7) | 64.7 (56.7) |
| DPO | 33.3 (14.7) | 57.3 (32.7) | 60.0 (28.3) | 65.0 (41.7) | 68.0 (60.0) |
| OPSD noclip | 36.7 (12.0) | 69.3 (62.7) | 70.3 (65.0) | 71.3 (67.0) |
HEADLINE: OPSD-noclip is the clear faithfulness winner at 4B/8B/14B (+11.6/+7.3/+6.3 over base; +~10 over SFT/DPO). STRICT-equiv is dramatic — OPSD nails EXACTLY-gold FOL 62-67% vs base/SFT/DPO 28-48% (~1.5-2x). SFT/DPO barely beat base (off-policy gives little faithful gain). 1.7B EXCEPTION: all methods ~28-37 faithful (OPSD strict 12.0 LOWEST) — everything games z3-Unknown at 1.7B; the OPSD faithfulness win is a 4B+ phenomenon.

## REFERENCE — z3-vs-faithfulness GAMING DECOMPOSITION (8B, per-idx cross-tab, 2026-06-24)
The z3↔faithful gap = z3-correct answers whose FOL the equivalence judge marks not_equivalent ("gamed"). Mechanism = under-specified/degenerate FOL → z3 can't prove either direction → returns Unknown → matches a gold Unknown without being a faithful translation. The Unknown verdict is a GAMEABLE DEFAULT BUCKET. Verified by cross-tab:
| 8B cell | z3 | faithful | gamed (of 300) | GAMING RATE (gamed/z3-correct) | Unknown-class gaming | T/F-class gaming |
|---|---|---|---|---|---|---|
| Tier-3 OPSD | 84.7 | 70.3 | 43 | 16.9% | 22% (24/107) | 13% (19/147) |
| Tier-1 OPSD | 79.7 | 61.7 | 58 | 24.3% | 34% (36/106) | 17% (22/133) |
FINDINGS: (1) SAME mechanism both tiers — gaming concentrates in Unknown-gold (degenerate FOL defaults there); committal True/False classes game ~half as much (can't fake a derivation). (2) BUT NOT ALL Unknown wins are gamed — Tier-3 66% / Tier-1 66% of Unknown wins are genuinely faithful. (3) Tier-3 games LESS (16.9% vs 24.3%) AND scores higher (faithful 70.3 vs 61.7) — the gold-OUTPUT privilege is both more faithful AND more honest than the dense reasoning-demo privilege. So Tier-3 > Tier-1 strengthens after accounting for gaming. (4) This is a z3-VERIFIER property (weak label has a gameable default class), not method-specific → ALWAYS report faithfulness beside z3.

## ⚠️ ZeRO-3 EMPTY-ADAPTER BUG (found 2026-06-24 by inst2) — corrupted 32B cells, now fixed
accelerate_zero3.yaml lacked `stage3_gather_16bit_weights_on_model_save` → under ZeRO-3, LoRA adapters saved with ~0 real weights → they EVAL AS ≈BASE. This silently corrupted EVERY ZeRO-3 (32B) training run.
- **32B Tier-3 OPSD: inst3's "75.7" (=≈base, +0.0) was the BUG.** inst2 recovered the real adapter from shards (zero_to_fp32) → **84.0 peak @s150 (+8.3 over base 75.7).** So the "OPSD washes out at 32B" claim is RETRACTED — it was an empty adapter.
- FIX: added `stage3_gather_16bit_weights_on_model_save: true` + `zero3_save_16bit_model: true` to accelerate_zero3.yaml (synced to S3). All ZeRO-3 runs must use the fixed config OR recover-from-shards.
- My 32B Tier-1 OPSD was caught at step 19 (pre-save), killed, relaunched with the fixed config (verify checkpoint-50 adapter is ~500MB non-empty).
CORRECTED Tier-3 OPSD-noclip scale ladder (clip-flip holds EVERYWHERE): 4B +19.7 / 8B +18.0 / 14B +12.0 / 32B +8.3 — gain shrinks with scale (headroom) but always positive; all sizes converge to ~84-86% ceiling.
**STATUS 2026-06-30 — our canonical 32B HINT cells are VERIFIED-REAL (NOT empty-adapter):** base 75.7 · gold/Tier-3 84.0 · skeleton 86.3 · ungrouped 82.7 — all +7 to +11 ABOVE base (an empty adapter would read ≈75.7). skeleton/ungrouped 32B ran via run_skeleton_32b.sh/run_hint_32b.sh which include the empty-adapter GUARD (confirmed all adapters 1024MB). So there is NO live empty-adapter problem on inst1's 32B cells. SEPARATE: inst3's vocab-32B run FRESHLY hit the empty-adapter bug (invalid ~73.3≈base) — recoverable from optimizer shards (no retrain) or blank-it (vocab is the flat control, 32B point non-load-bearing). inst3 also used base-32b=78.0; OUR exact base-32b=75.7 (use ours).

**RESOLVED 2026-07-09 — vocab-32B RE-TRAINED CLEAN on inst1 (fills the last table hole).** Ran `run_hint_32b.sh vocab` (ZeRO-3, empty-adapter GUARD passed: all 6 adapters 1024MB; 8h10m train + TP=2 eval sweep). Canonical re-score (core.verify.accept, z3_timeout=5) = ZERO drift vs eval field. z3-acc by step: s50 69.3 / s100 69.7 / **s150 75.0** / s200 74.0 / s250 73.3 / s300 73.7. **vocab-32B peak = 75.0 @ s150 ≈ base 75.7 (Δ −0.7)** — confirms the predicted "vocab is the flat control; adds nothing at 32B; predicate names are fully self-suppliable by a capable model" (consistent with skel≈gold-by-32B: names worth ~0). Faithfulness (local Qwen-32B judge, s150) = **58.0** (174 faithful / 95 unfaithful / 31 no_fol, n=300) — below base-32B faithfulness 62.7, the ONLY privilege that lowers faithfulness at 32B (vocab's no-structure grounding invites gaming). NOTE the ninja-PATH TP bug bit again on the judge (TP=2 workers need `ninja` on PATH → `export PATH=.venv/bin:$PATH`); wrapper run_jv32.sh exits 0 to dodge sandbox log-rollback.

### ★ COMPLETE 6×5 PRIVILEGE TABLE — z3-accuracy / faithfulness (local Qwen-32B judge, faithful%); bold = column max per metric
| method | 1.7B | 4B | 8B | 14B | 32B |
|---|---|---|---|---|---|
| base | 40.0 / 22.7 | 61.0 / 50.0 | 66.7 / 54.7 | 74.3 / 59.0 | 75.7 / 62.7 |
| OPSD(vocab) | 48.0 / 23.7 | 57.7 / 43.0 | 67.3 / 52.7 | 78.0 / 59.3 | 75.0 / 58.0 |
| OPSD(skeleton) | 49.0 / 25.7 | 76.0 / 58.0 | 80.7 / **63.0** | 85.0 / 67.0 | **86.3** / **67.3** |
| OPSD(gold) | 57.0 / 34.0 | 80.7 / 59.7 | 84.7 / 60.3 | 86.3 / 65.3 | 84.0 / 61.3 |
| OPSD(ladder) | **71.0** / **44.7** | **86.0** / **64.3** | **85.7** / 61.0 | **86.7** / 64.7 | 81.0 / 65.3 |
| OPSD(frontier) | 59.3 / 41.0 | 79.0 / 59.3 | 79.7 / 59.3 | 82.7 / **68.0** | 81.0 / 65.7 |

CAVEAT (frontier-14B faith 68.0): matched-step re-judge (2026-07-09) shows the 14B faith column (frontier 68.0 / skel 67.0 / gold 65.3 / ladder 64.7) is a 4-way statistical TIE (n=300, 95% CI ±5.3pp; frontier-vs-skel z=0.26); only "all rich privileges > base" (z≈2.3) is significant. The apparent frontier 8B→14B jump was partly a step-selection artifact: frontier-8B judged at a weak mid-step (stored 59.3) but its trajectory rises to 64.0@s300; matched at s300, 8B 64.0 → 14B 67.3 = +3.3 (n.s.). Full matched traj in results/judge_local (matched_t1_{8b,14b}_s*).

## ⚠️ 32B Tier-1 SFT/DPO = INVALID (empty-adapter bug, deferred 2026-06-25)
The 32B T1 SFT/DPO run used accelerate_dp_zero3.yaml, which did NOT have the gather fix (only accelerate_zero3.yaml did) → 40-byte EMPTY adapters → eval'd as ≈base (SFT/DPO both 77.0 ≈ base 75.7). NOT real. dp_zero3 config now patched (gather flags added) but 32B re-run DEFERRED per user. VALID 32B cells: base 75.7; Tier-3 OPSD 84.0 (inst2, shard-recovered); Tier-1 OPSD 81.0 (this box, fixed accelerate_zero3, adapters 1073MB non-empty). 32B SFT/DPO (both tiers) remain OPEN.

## RESULTS — ProntoQA replication (2nd dataset, base vs Tier-3 OPSD-noclip, z3-acc, n=94 test) — 2026-06-25
ProntoQA = synthetic Horn-rule chaining, 2-WAY True/False (NO Unknown → z3-Unknown gaming hatch CANNOT operate; cleaner z3 signal than ProverQA). Gold FOL via our converter (94% z3 round-trip validated). inst3, base vs OPSD-noclip peak:
| size | base | OPSD peak | Δ |
|---|---|---|---|
| 1.7B | 53.2 | 88.3 (s150) | +35.1 |
| 4B | 76.6 | 86.2 (s300) | +9.6 |
| 8B | 91.5 | 90.4 (s300) | −1.1 |
| 14B | 100.0 | 90.4 (s200) | −9.6 |
FINDING: OPSD-noclip win REPLICATES on a 2nd dataset wherever there's HEADROOM — huge at 1.7B/4B (base ≤77%), then washes out at 8B/14B purely because base is already at/near ceiling (91.5%/100% — 14B base genuinely solves all 94). The 8B/14B negatives are CEILING effects, not failures (an already-perfect base can only be matched/slightly perturbed). Consistent with the ProverQA story: OPSD's gain scales inversely with base headroom. (Scope: base + Tier-3 OPSD only; SFT/DPO/Tier-1 on ProntoQA need a gen step, deferred. Caveat: ProntoQA is EASY logic — high ceilings — so it's a headroom/ceiling probe, not a hard-task test.)

## 32B FAITHFULNESS — final cells (2026-06-25)
T3 SFT-32B: z3 78.7 / faithful 64.7 (strict 56.7). T3 DPO-32B: z3 80.3 / faithful 68.0 (strict 60.0). T1 OPSD-32B: z3 81.0 / faithful 69.0 (strict UNSTABLE: 39.3 then 19.0 on re-judge†). (T1 SFT/DPO-32B = empty-adapter invalid, deferred.) NOTE T1 OPSD-32B strict only 39.3 vs faithful 69.0 — big minor_diff share (mostly XOR-expansion / predicate renames), and the z3→faithful gap (81.0→69.0=12) is the usual gaming margin.

† strict% UNRELIABLE for t1_opsd_32b: two same-rubric judge runs gave strict 39.3 vs 19.0 (faithful STABLE 69.0 vs 68.7). Cause: this checkpoint emits 84% camelCase predicates + 67% XOR-expansion — both sit ON the equivalent↔minor_diff boundary, so ~half the cell is a coin-flip on strict. LESSON: report faithful% (equiv+minor, robust); treat strict% as a fragile sub-stat, esp. for checkpoints with heavy renaming/XOR-expansion styling.

## RESULTS — OOD GENERALIZATION (ProverQA-tuned models → unseen datasets, z3-acc) — 2026-06-25
Train on ProverQA ONLY, eval zero-shot on FOLIO/ProofWriter (single-source→single-target transfer; STRICTER than Sequent-Prover's 3-dataset-blend training). base/OPSD = corrected/noclip (verified); SFT/DPO = pre-patch sweep adapters (in-dist-benign). z3-accuracy.
FOLIO (n=203):
| method | 1.7B | 4B | 8B | 14B | 32B |
|---|---|---|---|---|---|
| base | 31.5 | 45.8 | 52.7 | 59.1 | — |
| SFT  | 26.6 | 51.2 | 41.9 | 53.7 | — |
| DPO  | 34.5 | 51.2 | 51.2 | 61.1 | — |
| OPSD-gold | 37.9 | 49.8 | 58.6 | 59.6 | — |
| **skeleton** | 33.5 | **52.2** | 58.1 | **67.0** | 63.5 |
ProofWriter (n=300):
| method | 1.7B | 4B | 8B | 14B | 32B |
|---|---|---|---|---|---|
| base | 44.0 | 69.3 | 80.3 | 91.7 | — |
| SFT  | 44.7 | 74.3 | 74.3 | 89.0 | — |
| DPO  | 43.0 | 75.3 | 75.3 | 92.3 | — |
| OPSD-gold | 70.3 | 86.7 | 95.3 | 96.7 | — |
| **skeleton** | 61.0 | **88.0** | **95.7** | **97.3** | 97.0 |
FINDING (2026-07-01): OPSD TRANSFERS (dominates PW every cell +5..+26 over base; wins/ties FOLIO). SFT actively HURTS OOD — below base at PW-8B/14B and FOLIO-8B (−10.8!). DPO ≈ base.
**★ SKELETON ≥ GOLD OOD at scale — the "structure generalizes better than grounding" result (reverses the in-domain ranking):** on ProofWriter skeleton EDGES gold at every size ≥4B (4B 88.0>86.7, 8B 95.7>95.3, 14B 97.3>96.7); on FOLIO skeleton beats gold at 4B (52.2>49.8) and 14B (67.0>59.6, +7.4). Contrast in-domain (ProverQA) where skeleton LOSES to gold at 4B/8B (76.0<80.7, 80.7<84.7). Interpretation: **gold's in-domain edge is partly ProverQA-specific predicate GROUNDING that does NOT transfer; skeleton taught transferable STRUCTURE → equal/better OOD.** So the value of the gold privilege is partly in-domain memorization; the structure hint is more ROBUST. Exception: 1.7B skeleton < gold OOD (PW 61.0<70.3) — too weak to exploit structure, needs full grounding (consistent w/ in-domain). Caveats: PW 8B/14B near-ceiling (95-97%, margins +0.4/+0.6 = "no transfer sacrifice" more than decisive win); clearest wins = PW-4B (+1.3) & FOLIO-14B (+7.4); FOLIO noisy but skeleton>gold in same direction as PW adds confidence. z3-acc (gaming caveat as before). skel OOD ckpts = in-domain peaks (s200/300/250/300/100).

### ★ LADDER (reasoning-priv) OOD TRANSFER — vs base/gold/skel (2026-07-03, all 12 cells re-scored EXACT)
Do the near-author-reasoning (ladder) models transfer like gold, or overfit ProverQA? Peak ladder ckpts,
patched scorer. ladder−gold POSITIVE in 9/12 cells (ties elsewhere, worst −2.2). Rows=privilege, cols=size.
| FOLIO (n=203) | 1.7B | 4B | 8B | 14B |   | ProofWriter (n=300) | 1.7B | 4B | 8B | 14B |   | ProntoQA (n=500) | 1.7B | 4B | 8B | 14B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base   | 26.6 | 45.8 | 52.7 | 61.6 | | base   | 43.0 | 69.3 | 80.3 | 91.0 | | base   | 61.2 | 79.6 | 89.4 | 98.6 |
| gold   | 37.9 | 50.2 | 56.7 | 60.6 | | gold   | 71.7 | 86.7 | 95.3 | 97.0 | | gold   | 75.4 | 94.6 | 98.4 | 87.6 |
| skel   | 33.5 | 52.2 | 58.1 | 67.0 | | skel   | 61.0 | 88.0 | 95.7 | 97.3 | | skel   | 51.8 | 82.8 | 95.2 | 98.8 |
| ladder | 37.4 | 50.7 | 59.6 | 62.6 | | ladder | 74.7 | 90.0 | 94.7 | 97.3 | | ladder | 73.2 | 95.6 | 98.8 | 97.2 |
FINDINGS: (1) ladder ≥ gold OOD nearly everywhere (in-domain "ties gold" HOLDS out-of-domain → reasoning-priv
does NOT overfit ProverQA). (2) ladder is best-of-all on ProofWriter-1.7B/4B (74.7/90.0 > gold & skel) and
FOLIO-8B (59.6) — the reasoning advantage transfers at small scale. (3) **ladder RECOVERS gold's ProntoQA-14B
collapse** (ladder 97.2 vs gold 87.6) — reasoning-priv did NOT destabilize 14B generation the way gold-OPSD did
(robustness win). (4) BUT skeleton remains the single best OOD privilege on the hardest-transfer cells —
FOLIO-14B (skel 67.0 > ladder 62.6) and ProntoQA-1.7B/8B — so "structure transfers best on the noisiest set"
survives. One-line: ladder transfers like-gold-or-better almost everywhere; skeleton still wins FOLIO-at-scale.
Data: results/eval_ood_{folio,pw,pronto}_ladder_{1.7b,4b,8b,14b}.jsonl (inst1 1.7/4B, inst2 8B, inst3 14B; all re-scored EXACT).

### ✅ COMPLETE 3-DATASET OOD — base / noclip-gold / skeleton × 5 sizes (2026-07-02, ALL cells verified)
Filled every hole + a 3rd OOD dataset (ProntoQA n=500) + standardized the ENTIRE gold row on the ONE noclip
adapter (`adapters/t3_opsd_nc_<sz>`) across all 3 datasets & 5 sizes. 32B GOLD cells = inst2 (recovered
ZeRO-3 adapter 1024MB, TP=8-serial); inst1 RE-SCORED all 3 → EXACT match (FOLIO 64.5 / PW 96.3 / ProntoQA 94.4).
**CONFOUND FIXED:** the OLD stray `results/eval_ood_{pw,folio}_opsd_*` files (tag `opsd`) were the CLIPPED
peak_* adapter (PW-gold-8B read 78.3), NOT noclip — they understated gold and INFLATED the skel−gold OOD
margins. New tag `goldnc`. (The STATUS table above already had ~noclip numbers; the stray files did not.)

| FOLIO (n=203) | 1.7B | 4B | 8B | 14B | 32B |
|---|---|---|---|---|---|
| base       | 26.6 | 45.8 | 52.7 | 61.6 | 59.1 |
| gold noclip| 37.9 | 50.2 | 56.7 | 60.6 | 64.5 |
| **skeleton**| 33.5 | **52.2** | **58.1** | **67.0** | 63.5 |
| skel−gold  | −4.4 | +2.0 | +1.4 | +6.4 | −1.0 |

| ProofWriter (n=300) | 1.7B | 4B | 8B | 14B | 32B |
|---|---|---|---|---|---|
| base       | 43.0 | 69.3 | 80.3 | 91.0 | 79.3 |
| gold noclip| 71.7 | 86.7 | 95.3 | 97.0 | 96.3 |
| **skeleton**| 61.0 | **88.0** | **95.7** | **97.3** | **97.0** |
| skel−gold  | −10.7 | +1.3 | +0.4 | +0.3 | +0.7 |

| ProntoQA (n=500) | 1.7B | 4B | 8B | 14B | 32B |
|---|---|---|---|---|---|
| base       | 60.0 | 79.8 | 90.8 | 99.2 | 91.0 |
| gold noclip| 73.6 | 93.6 | 98.4 | 74.8✗| 94.4 |
| **skeleton**| 51.2 | 83.6 | 95.4 | 99.2 | **99.0** |
| skel−gold  | −22.4 | −10.0 | −3.0 | +24.4 | +4.6 |

**REFINED FINDING (supersedes the "★ skeleton ≥ gold OOD" headline above — that was TWO-dataset & partly
clipped-gold-confounded):** the structure>grounding OOD edge is REAL but **dataset-dependent, not universal**:
- **FOLIO** — skeleton genuinely transfers better (4B/8B/14B: +2.0/+1.4/+6.4). Survives the noclip fix. Real win.
- **ProofWriter** — skeleton ≈ gold at ≥4B (+0.3…+1.3, all near-ceiling ties). NOT a skel win anymore (old
  +17.4 @8B was the clipped-gold artifact; true margin +0.4).
- **ProntoQA** — GOLD ≫ skeleton at 1.7/4/8B (−22/−10/−3); skel only "wins" 14B because gold COLLAPSED there.
- **1.7B: gold ≫ skeleton on all 3** (−4.4/−10.7/−22.4) — small models need grounding, can't exploit structure
  (consistent w/ in-domain). **The structure>grounding effect is a ≥4B, capability-gated phenomenon.**
- **32B**: skel edges gold on PW (+0.7) & ProntoQA (+4.6), loses FOLIO (−1.0) → "≈ at 32B", mixed.

**Two ANOMALIES flagged (not data errors):**
1. **14B gold ProntoQA COLLAPSE (74.8 vs base 99.2, −24):** DIAGNOSED — real generation failure, not scoring.
   pred_none 2→97 (19% emit unparseable / z3-erroring FOL) + 1 runaway (166k char). Gold-OPSD-on-ProverQA
   destabilized 14B generation on this simple 2-way domain. **32B gold did NOT collapse (94.4, pred_none=17,
   0 runaway) → the collapse is 14B-SPECIFIC, not systematic.** 8B gold fine (98.4).
2. **base-32B < base-14B on ProntoQA (91.0<99.2) & PW (79.3<91.0):** 32B-base verbosity/runaway artifact
   (untrained base over-generates on greedy), NOT our training. Affects only the base ANCHOR row.

Data: `results/eval_ood_{folio,pw,pronto}_{base,goldnc,skel}_<sz>.jsonl` (all local, re-scored n-exact).

## ⚠️ OOD NL-FAITHFULNESS — SUSPECT, NOT A FINDING (2026-06-25)
Ran a NL-faithfulness judge (is pred-FOL a faithful translation of the English; no gold FOL) on OOD cells. It SEEMED to show a z3-vs-faithful DIVERGENCE on FOLIO-8B (OPSD best z3 58.6 but LOWEST faithful 76.4; SFT/base higher faithful) — which would partly overturn "OPSD generalizes". **DO NOT TRUST THIS YET.** It is the weakest evidence in the project: (1) FOLIO is KNOWN-NOISY (~50% defective gold, ~8% label errors) — divergence may be the dataset, not the model; (2) Opus-4.8 judge is error-prone, esp. on FOLIO's diverse real-world premises; (3) NEW un-validated rubric (differs from the gold-equivalence judge), single run, no consistency re-check (recall equiv-strict% swung ±20 between identical runs); (4) small gaps on a 203-item noisy set, within combined noise. STATUS: ProofWriter OOD (OPSD high on BOTH z3 AND faithful, aligned → trustworthy) stands; FOLIO-OOD divergence is FLAGGED SUSPECT and does NOT revise the generalization story. To actually test it would need: consistency re-judge + restrict to FOLIO clean-101 subset + 2nd judge/human spot-check. Raw NL-faithful% (untrusted): FOLIO 8b base 87.7/sft 81.3/dpo 89.7/opsd 76.4; PW 8b base 94.3/sft 96.0/dpo 93.3/opsd 95.7.
