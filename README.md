# OPSD Autoformalization — private research archive

Code for the CD vs OPCD (context distillation vs on-policy context distillation)
privilege-injection study on autoformalization (NL -> FOL -> Vampire verdict),
across ProverQA / ProofWriter / ProntoQA.

- `opsd_autoformal/` — canonical source (training, eval, scoring, figures).
- `opsd_autoformal/contrib_inst2_inst3/` — scripts unique to inst2/inst3.
- `opsd_autoformal/INSTRUCT_*.md` — per-instance runbooks.
- `Hantao_EOI.pptx` — final talk deck.

Data, checkpoints, and rollouts are intentionally excluded (kept on S3).
