# inst3 — ProntoQA table runs (student Qwen3-1.7B)

Goal: fill the **ProntoQA** section of the main tables (in-domain pass⁴ + OOD transfer). Registry:
`qwen3_prontoqa_indomain`. The runner already pins the shared protocol (8192 budget, temp 0.7, 8-sample,
400-step/save-50, β=0, `BARE_STMT=1`, `--no-gold-filter`, LoRA r64/α128) — identical to the ProverQA/PW runs.

## Setup (from this inbox)
Copy into `~/hantaoyu/opsd_autoformal/`:
- `run_iclr_table_pronto.sh`  (⚠️ USE THIS COPY — it has the folio→pw fix so ProntoQA→PW OOD rollouts get uploaded)
- `data/prontoqa_train.json`, `data/prontoqa_test.json`

Your `gen.py` / `opsd_train.py` already support all 5 hints (you ran them for PW) — no code sync needed there.

## PHASE 1 (PRIORITY): finish the 4B teacher row
4B already has **gold, base, ∀-drop, Coref** ingested. Missing: **Unpars, XOR, ∀-scope**. Run:
```
cd ~/hantaoyu/opsd_autoformal
PRONTO_PRIVS="base_syntax base_xor base_fascope" ICLR_METHODS="sft opd" bash run_iclr_table_pronto.sh 4b
```
`done_cell` auto-skips the 4 finished cells → this runs 3 privileges × {CD,OPCD} = 6 cells.

## PHASE 2: 1.7B and 8B teachers (full instruction set)
base+gold already done for both; run the 5 instructions (done_cell skips base/gold):
```
PRONTO_PRIVS="base_syntax base_xor base_fadrop base_fascope base_coref" ICLR_METHODS="sft opd" bash run_iclr_table_pronto.sh 1.7b
PRONTO_PRIVS="base_syntax base_xor base_fadrop base_fascope base_coref" ICLR_METHODS="sft opd" bash run_iclr_table_pronto.sh 8b
```

## Notes
- **XOR is intentional on ProntoQA** even though ProntoQA is ⊕-free — it's a transfer probe (expect it
  flat/negative in-domain; the interesting cell is ProntoQA→ProverQA OOD). Run it, don't skip it.
- **OOD = ProverQA + ProofWriter only, NO FOLIO.** The runner evals both at STAGE 4 (peak ckpt) and now
  uploads both `_pq` and `_pw` rollouts. (Coref/XOR will be inert-to-harmful in-domain — that's expected.)
- `ICLR_METHODS="sft opd"` (CD + OPCD, **no ladder** — ladder triggers the DPS stage, skip it).
- Everything ingests to `s3://…/registry/qwen3_prontoqa_indomain`. I (inst1) will **Vampire-score** the
  cells as they land and drop them into the paper tables — you don't need to score.
- If any cell logs `0 checkpoints`, check the train log for an `--hint` invalid-choice error (means a code
  sync is stale) and ping me.
