# Overnight research — why OPD dislikes privilege while SFT/DPS like it (KL/entropy)

Goal (user, going to bed): concrete ICLR-ready answer by morning. Substrate = ProverQA 1.7B canonical
cells (S3 `qwen3_1.7b_seeing_1.7b_<priv>_<method>`, method opd/sft/ladder=DPS), adapters pulled to
`/opt/dlami/nvme/s3cells`, rollouts `/opt/dlami/nvme/s3cells_roll[_s0]`. Correct 1.7B self-teacher.

## Canonical facts (established earlier)
- Accuracy base→gold Δ: OPD +8.4 (50.2→58.6) < SFT +12.7 (50.4→63.1) ≈ DPS +12.6 (51.5→64.1). OPD gains LEAST.
- KL(gold-teacher‖student) ≫ KL(base) for ALL methods (privilege shifts teacher far from student) — shared, not OPD-specific.
- Free-gen FOL entropy (canon1p7): gold_opd 0.111 ≫ gold_sft 0.020 / gold_ldr 0.064; gold RAISES it uniquely for OPD.

## H1 (content deficit) — REFUTED
"OPD doesn't absorb the gold content." `nll_absorb.py` (teacher-force each student on gold FOL,
NLL on privilege-dependent tokens = positions where gold-in-context raises token prob under base model):
N=200: gold_opd 2.28, gold_sft 2.63, gold_ladder 2.04, all base ~10, base_model 11.26.
=> ALL gold cells absorb equally; OPD is even BEST. Content is NOT the gap.

## H2 (knowledge-DEPLOYMENT gap) — the refined mechanism (testing)
Dissociation: **equal knowledge (teacher-forced NLL on gold FOL ~2, OPD best) but unequal deployment
(free-gen accuracy OPD 58.6 < 63/64).** OPD's on-policy KL-to-privileged-teacher objective raises the
student's per-token prob on gold tokens (hence low TF NLL) but does NOT teach a COMMITTED generation
policy: the teacher's target is conditioned on gold the student lacks at gen time, so free generation
is hedged/high-entropy. SFT/DPS distill a committed trajectory → knowledge & deployment coincide.

## Experiments
- [DONE] `nll_absorb.py` (N=200) → `results/section2/overnight/nll_absorb.json`. H1 refuted.
- [RUNNING] `gen_commit.py` (N=300, GPU1) → free-gen FOL entropy + top1 + corr(H,correct) per cell.
  Predict: gold_opd uniquely high H / low top1; corr(H,correct)<0.
- [TODO] Dissociation figure: content(NLL) vs generation(acc) — OPD off the diagonal.
- [TODO optional] context-gap: OPD teacher-forced entropy (given gold prefix, low) vs free-gen entropy
  (own prefix, high) at same positions = the deployment gap made explicit.
- [TODO] ICLR writeup: `results/section2/overnight/ANSWER.md` — mechanism + figure + honest caveats
  (single seed1; ProverQA substrate, math corroboration pending inst2/inst3 OPD-gold).

## Tooling
`nll_absorb.py`, `gen_commit.py` (both reuse mech_entropy_kl base_ctx/gold_ctx; load base + PEFT adapters,
checkpoint-400). Cells map hardcoded. Logs in `logs/section2/overnight/`.
