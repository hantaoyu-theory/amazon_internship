# Table 6 (Olmo3-32B→7B) — provenance of every number

Verified 2026-09-04. Table 6 reports pass⁴/avg@8 improvement over the no-privilege base OPCD,
for two trained-on sets (ProverQA, ProofWriter) × {gold, matched instruction}, on three targets
(ProverQA, ProofWriter, ProntoQA). Every cell is now backed by a committed file:

| Column | Metric | Backing file (committed) | Solver / mode | Matches draft? |
|---|---|---|---|---|
| **In-domain** (PQ→PQ, PW→PW) | avg@8, pass⁴ | `run_metrics/olmo3_{proverqa,proofwriter}_indomain/checkpoint/olmo3_7b_seeing_32b_{base,gold,base_coref,base_fadrop}_opd/soft/seed1/stats.json` → `metrics.z3_acc`, `metrics.pass4` | **z3**, open-world | **exact** (e.g. PW base 78.5/54.4, gold 92.1/81.2, fadrop 93.1/83.6; PQ base 63.4/43.5, gold 68.9/49.3, coref 70.7/53.2) |
| **→ProntoQA** (OOD) | avg@8, pass⁴ | `results/errorbars/{pq,pw}trained_olmo3_7b_seeing_32b_{...}__ProntoQA.json` (6 files, scored this session) | **Vampire, CWA** | **exact ±0.1** (base 82.8/61.1 & 80.9/59.2; gold −12.5 & −1.0; coref −1.3; ∀-drop +5.9) |
| **→ProverQA / →ProofWriter** (OOD) | avg@8, pass⁴ | `results/errorbars/{pq,pw}trained_olmo3_7b_seeing_32b_{...}__{ProverQA,ProofWriter}.json` | **Vampire**, open-world | within ~1 pt (scoring-run variance) |

## Solver caveat (worth a reviewer's eye)
The draft's Table 6 **in-domain** cells are **z3**-scored (the committed `stats.json`), whereas
Tables 1/5/7 (Qwen) are **Vampire**. On ProofWriter in-domain the two solvers differ a lot —
Vampire reads base at pass⁴ **65.8** vs z3's **54.4** — which changes the *size* of the in-domain
gold/instruction gains (not the ordering).

- **To keep the draft as-is:** Table 6 is fully backed by the files above. No change needed.
- **For solver consistency with Tables 1/5/7:** `build_table6_olmo.py` regenerates an **all-Vampire**
  Table 6 → `docs/table6_regen.tex`. There the in-domain gains shrink (base is a stronger Vampire
  baseline), but the qualitative story holds: matched instruction ≥ gold in-domain, and ≫ gold OOD
  (gold collapses OOD on both sets; instruction ≈ base or better).

## Rollout sources (S3, not committed — too large)
`s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/olmo3_{proverqa,proofwriter}_indomain/checkpoint/<cell>/soft/seed1/eval_rollouts/eval_olmo_*_{pronto,pw,pq,s<step>}.jsonl`
(the 6 `*_pronto.jsonl` were downloaded and CWA-scored with `FOL_PROVER=./bin/vampire python3 p4_boot.py <f> --mode cwa`).
