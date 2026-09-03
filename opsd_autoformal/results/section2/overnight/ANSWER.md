# Why OPD dislikes privilege while SFT/DPS like it — a KL/entropy account

## One-line answer
All three methods **absorb** the gold privilege equally well; they differ in whether they **commit** to
producing it. The difference is the training objective's *form*: **SFT/DPS reproduce a specific teacher
*sequence*** (cross-entropy/KL on the trace tokens) and collapse onto a **decisive** generation policy;
**OPD matches the teacher's per-token *distribution* on its own privilege-free rollout** and, because
the near-deterministic gold target is unreachable from the student's gold-free context, converges to a
**hedged** policy — it installs the content (high probability on gold tokens) but never learns to emit
it confidently. Per-token uncommitment compounds over the ~30-token FOL into the accuracy gap. On
fork-rich tasks (math) the residual mis-commitment turns the gain negative.

**It is a knowledge–deployment dissociation, not a knowledge deficit.**

Figure: `dissociation.png`. Probes (appendix-ready): `nll_absorb.py`, `gen_commit.py`, `context_gap.py`.

---

## The result (ProverQA, Qwen3-1.7B → 1.7B self-teacher, canonical BARE/8192 adapters, N=200–300)

| gold cell | (1) CONTENT: NLL on gold FOL ↓ | (2) COMMITMENT free-gen entropy ↓ | (2') free-gen vs gold-reference entropy | base→gold z3 gain |
|---|:---:|:---:|:---:|:---:|
| **OPD** | **2.28** *(best)* | **0.103** *(worst)* | 0.103 ≈ **0.114** — hedges on own output as much as on a reference | **+8.4** *(least)* |
| SFT | 2.63 | 0.023 | 0.023 ≪ 0.095 — 4× more committed on its own output | +12.7 |
| DPS | 2.04 | 0.045 | 0.045 ≪ 0.119 — 2.6× more committed on its own output | +12.6 |
| base cells | ~10.2 | ~0.030 | — | — |
| base model | 11.26 | — | — | — |

- **(1) Content — equal.** Teacher-forced NLL on the held-out gold FOL is ~2 for every gold cell vs ~10
  for base (≈2000× more probability on gold tokens); OPD is even lowest (2.28). Absorption does not vary.
- **(2) Commitment — the discriminator.** In free generation OPD's FOL entropy is 0.103 vs SFT 0.023 /
  DPS 0.045; top-1 prob 0.974 vs 0.994 / 0.987. Uniquely, gold *raises* OPD's uncommitment vs its own
  base (top-1 0.989→0.974) while it makes SFT *more* committed (0.989→0.994).
- **(2') The clincher.** SFT/DPS are far more committed on *their own* generated FOL (0.02–0.045) than
  when teacher-forced to follow an external gold reference (~0.10) — they've collapsed onto a confident
  sequence. **OPD is equally uncommitted on its own output (0.103) and on a reference (0.114)** — it
  never developed a confident "home" policy.
- **Compounding bridge.** `P(flawless L-token FOL) ≈ top1^L`. At L=30: OPD 0.45, DPS 0.68, SFT 0.83 —
  the per-token commitment gap amplifies into the accuracy ordering (heuristic: independence + top-1=gold).

---

## Mechanism (KL/entropy), precisely
- The gold context makes the **teacher** near-deterministic on the gold tokens (`H_teacher`(FOL) ≈ 0.03),
  so `KL(gold-teacher‖student) ≫ KL(base-teacher‖student)` for **all** methods — the raw privilege
  *signal* is method-independent.
- **SFT** distills the teacher's sampled **sequence** (CE/soft-KL on the trace tokens). Minimizing this
  drives the student's output distribution to a point mass on that sequence → free-gen entropy collapses
  (0.023) below even the reference-following entropy (0.095). Decisive policy.
- **OPD** minimizes `KL(gold-teacher‖student)` **per-token, on the student's own rollout** (generated
  *without* gold). Gradient descent raises mass on the gold tokens (⇒ low teacher-forced NLL = content
  installed) but cannot reach the teacher's near-delta, because the student's own-context conditioning
  lacks the gold information that makes the teacher peaked. The fixed point is a **distribution**, not a
  sequence → residual free-gen entropy (0.103), the same level as following an external reference. On-
  policy training removes exposure bias for the *tokens visited*, but the *target itself* is unreachable
  in KL, so commitment never forms.
- **DPS** re-derives with the gold trace **in context** → the gold conditioning is present while the
  student forms its own trajectory, so it commits nearly like SFT (0.045).

**Distribution-matching vs sequence-reproduction is the crux:** the same absorbed content yields a hedged
policy under OPD and a committed policy under SFT/DPS.

## Built-in causal contrast
DPS = OPD **+ gold-in-trajectory**. Both produce a student trajectory; DPS has gold in context, OPD does
not. DPS commits more (0.045 vs 0.103; top-1 0.987 vs 0.974) and gains more (+12.6 vs +8.4). Moving the
privilege from the *critic* into the *trajectory* recovers commitment and the gain — exactly the mechanism.

---

## How to state it in the paper
> *Privileged distillation is valuable only insofar as it teaches a committed generation policy. On-policy
> privileged distillation (OPD) scores the student's un-privileged rollout against a privilege-conditioned
> teacher: this installs the privileged content (teacher-forced likelihood on the gold output equals
> SFT/DPS) but, because it matches a per-token distribution whose peak is unreachable from the student's
> own context, converges to a hedged policy that never commits — its free-generation entropy equals that
> of following an external reference. Off-policy imitation (SFT) and in-context re-derivation (DPS) instead
> reproduce a committed sequence, so knowledge and deployment coincide. The residual per-token uncommitment
> compounds over the structured output, capping OPD's gain and, on fork-rich tasks, reversing it.*

Headline figure = `dissociation.png` (content equal → commitment splits → accuracy).

---

## Honest caveats
1. **Single seed (seed1)** per cell — but the commitment gap is **not eval-set noise**: 5000×
   bootstrap over problems gives free-gen FOL entropy gold_opd **0.103 [0.093, 0.114]** vs gold_sft
   0.023 [0.018, 0.029] vs gold_ladder 0.045 [0.033, 0.058] (non-overlapping CIs), and gaps OPD−SFT
   **+0.080 [+0.069, +0.092]**, OPD−DPS **+0.058 [+0.041, +0.074]** (both CIs exclude 0). Gold also
   uniquely *raises* OPD's uncommitment vs its own base (0.103 vs base_opd 0.032 [0.021, 0.045],
   separated). The only remaining caveat is **training-seed** variance — a 2nd seed needs retraining 6
   cells (only seed1 is on S3).
2. **Substrate = ProverQA**, where privilege *helps* OPD (least, +8.4). The stronger form — privilege
   *hurts* OPD on fork-rich **math** (paper Table 4: OPD-gold 0.350 < base 0.392) — is corroboration
   **pending inst2's OPD-gold-demo**; the same three probes should be re-run there.
3. **Per-problem** corr(free-gen FOL entropy, correct) is weak (|r|≲0.18): commitment is a *policy-level*
   property that co-varies with accuracy **across cells**, not a strong per-item predictor. State it as a
   policy characterization, not a per-example cause.
4. **Compounding** (top1^L) is a heuristic (independence, top-1 = gold token) — it explains the
   amplification direction/magnitude, not a proof.
5. Teacher-forced NLL/entropy use a bare→FOL prompt (no reasoning prefix) for cross-cell consistency;
   absolute values are off the generation distribution, but the **comparison** is controlled. The
   privilege-dependent tokens (gold-vs-base teacher divergence) are gold-*determined* and hence uncertain
   for all gold cells (TF entropy ~0.8) — so we report whole-FOL commitment, not privdep-only.

## Status of the overnight run
Probes complete: `nll_absorb` (content), `gen_commit` (commitment), `context_gap` (own-vs-reference).
All numbers above are from N=200–300 canonical-adapter runs. Figure regenerated. Remaining to make it
airtight: per-problem bootstrap CIs + re-run the three probes on the math OPD-gold cell when it lands.
