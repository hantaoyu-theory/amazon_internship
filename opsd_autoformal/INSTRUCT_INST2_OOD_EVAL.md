# INST2 — OOD eval on ProofWriter + FOLIO for every trained cell (SFT / DPS / OPD)

## What & why
Our 5 tables are all in-domain (ProverQA). We want to know whether the ordering (esp. **DPS ≥ SFT**)
holds **out-of-distribution** — hypothesis: SFT memorizes the teacher's token distribution while DPS/OPD
generalize better. We probe with **two** different logical-reasoning OOD sets:
- **ProofWriter** (rule-based entailment, 300 items)
- **FOLIO** (expert-written NL↔FOL, 203 items)

**Your job:** for every SFT / DPS(ladder) / OPD cell across all 5 tables, take the checkpoint with the
**highest in-domain ProverQA eval score** (`peak_step`), and eval it on **both** OOD sets (greedy,
temp 0), z3-scored. Skip cells with no checkpoint.

## Tables & cells covered
- 5 (student, privilege) tables: `(1.7b,gold) (1.7b,base) (4b,gold) (4b,vocab) (4b,base)`
- 3 columns each: `sft`, `ladder`(=DPS), `opd`
- authors `1.7b 4b 8b 14b 32b` (any absent box auto-skips with a `SKIP` line — expected, not an error;
  e.g. the deleted gold-32B-OPD cells and any not-yet-trained ones).
- Each surviving cell is eval'd on BOTH proofwriter and folio → up to ~140 evals.

## Setup (once)
```bash
cd /home/ubuntu/hantaoyu/opsd_autoformal            # inst2's checkout
source /home/ubuntu/hantaoyu/.venv/bin/activate      # inst2's venv (the llm env you used for CF)
export HF_HOME=/opt/dlami/nvme/hf

region=eu-south-1; B=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal
aws s3 cp $B/run_ood_eval.sh . --region $region
aws s3 cp $B/eval.py . --region $region
aws s3 cp $B/train_common.py . --region $region
aws s3 cp $B/prompts_opsd_style.py . --region $region
aws s3 sync $B/core core --region $region
aws s3 cp $B/data/proofwriter_gold_test.json data/proofwriter_gold_test.json --region $region
aws s3 cp $B/data/folio_test.json           data/folio_test.json           --region $region
chmod +x run_ood_eval.sh
mkdir -p logs results
```

## Run (all 5 tables x both OOD sets; uses up to 8 GPUs, evals run 8-way parallel)
```bash
nohup ./run_ood_eval.sh > logs/ood_eval.log 2>&1 &
```
Or one table at a time (still both OOD sets): `./run_ood_eval.sh 4b vocab`.

The script pulls each cell's peak adapter once, then fans out proofwriter+folio evals 8 at a time. Each
eval is a single-GPU vLLM run (~a few min). Whole sweep ≈ 2–3 h depending on how many cells have
checkpoints.

## What it does
1. **Peak-checkpoint selection:** reads `peak_step` from each box's
   `registry/.../checkpoint/<box>/soft/seed1/eval_scores.json` (the in-domain ProverQA peak). Pulls that
   exact checkpoint, trying BOTH path forms — nested `.../soft/seed1/checkpoints/checkpoint-N/` AND flat
   `.../soft/seed1/checkpoint-N/` (they differ across old/new boxes).
2. **OOD eval:** `eval.py --data <proofwriter|folio> --temperature 0 --max-new 8192` (greedy), z3-scored
   `answer_correct` vs the OOD gold. Same BARE prompt as everything else. The adapter is pulled ONCE and
   reused for both OOD sets.
3. **Skips** boxes with no `peak_step`/adapter (prints SKIP) and cells already done (idempotent — safe to
   re-run; only new evals run).

## Outputs (auto-uploaded — no manual ingest)
- `s3://.../registry/qwen3_proverqa_newprompt/ood_eval_all.json` — the deliverable: nested
  `results[oodset][student:priv][author][col] = {overall, committal, n}` for proofwriter AND folio.
- Per box: `.../checkpoint/<box>/soft/seed1/ood_scores.json` (`{proofwriter:{...}, folio:{...}}`)
  + raw `.../eval_rollouts/eval_ood_proofwriter.jsonl` and `eval_ood_folio.jsonl`.
- Locally: `results/ood_eval/`.

`overall` = accuracy on all items; `committal` = on the True/False subset (proofwriter 203, folio 134).

## GPU hygiene (bitten before)
- Confirm GPUs free before launch: `nvidia-smi --query-compute-apps=pid --format=csv,noheader` empty.
- If a run dies, kill leftovers by exact PID:
  `nvidia-smi --query-compute-apps=pid --format=csv,noheader | sort -u | xargs -r kill -9`, then confirm
  `nvidia-smi` ~0 MiB before relaunching. Never a broad `pkill`.
- Reads adapters + writes only the OOD files per box — does NOT touch inst1's base/vocab boxes or inst3's
  32B runs.

## Report back
Paste `ood_eval_all.json` (or its S3 path). inst1 pairs it against the in-domain z3 to compute the
**in-domain→OOD drop per method** on each of the two OOD sets (the SFT-vs-DPS generalization-gap tables —
the whole point).

## Sanity check (first cells)
- Both OOD accuracies will be **lower** than in-domain ProverQA (expect a drop). FOLIO is usually harder
  than ProofWriter.
- Key comparison is the *relative* drop: if DPS's ProverQA→OOD drop is **smaller** than SFT's on both
  sets, that supports "SFT memorizes, DPS generalizes."
- If a cell's OOD acc is ~0 or ~33% (chance on 3-way), check the log — likely a format/parse issue,
  ping inst1.
