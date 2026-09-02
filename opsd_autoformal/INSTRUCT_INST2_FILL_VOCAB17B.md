# INST2 — Fill CF + OOD for the vocab→1.7B table (Part A)

## What & why
The vocab→1.7B table finished TRAINING after your earlier CF/OOD sweeps, so all 15 of its trained cells
have z3 accuracy but **no counterfactual (CF) and no OOD (ProofWriter/FOLIO) numbers**. Your job: run CF and
OOD on this one table so every cell has z3 / CF / proofwriter / folio, and **ingest the numbers into the
per-box stats files** (cf_scores.json, ood_scores.json) so inst1's table build picks them up.

Scope = exactly the 15 cells: student **1.7b**, privilege **vocab**, authors **1.7b 4b 8b 14b 32b**,
columns **sft / ladder(=DPS) / opd**. (These are the only cells you own — inst3 handles the stragglers.)

## Setup (once)
```bash
cd /home/ubuntu/hantaoyu/opsd_autoformal
source /home/ubuntu/hantaoyu/.venv/bin/activate      # your llm env
export HF_HOME=/opt/dlami/nvme/hf
region=eu-south-1; B=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal
# pull the UPDATED runners (default authors now include the 1.7b self-row) + deps
aws s3 cp $B/run_cf_table.sh . --region $region
aws s3 cp $B/run_ood_eval.sh . --region $region
aws s3 cp $B/gen.py . --region $region
aws s3 cp $B/eval.py . --region $region
aws s3 cp $B/prompts_opsd_style.py . --region $region
aws s3 cp $B/train_common.py . --region $region
aws s3 sync $B/core core --region $region
aws s3 cp $B/data/proverqa_cf_final.json      data/proverqa_cf_final.json      --region $region
aws s3 cp $B/data/proofwriter_gold_test.json  data/proofwriter_gold_test.json  --region $region
aws s3 cp $B/data/folio_test.json             data/folio_test.json             --region $region
chmod +x run_cf_table.sh run_ood_eval.sh
mkdir -p logs results
```

## Run (both, one after the other — each uses all 8 GPUs)
```bash
# 1) Counterfactual faithfulness for the vocab->1.7b table (all 5 authors incl the 1.7b self-row)
nohup bash -c './run_cf_table.sh 1.7b vocab && ./run_ood_eval.sh 1.7b vocab' > logs/fill_vocab17b.log 2>&1 &
```
- `run_cf_table.sh 1.7b vocab` → generates C1 (32B/… + vocab on CF) and C2 (1.7B base seeing the vocab
  trace) traces if missing, then evals the sft/ladder/opd peak adapters on the 763 CF set. Authors now
  default to `1.7b 4b 8b 14b 32b` (self-row included). ~1–2 h.
- `run_ood_eval.sh 1.7b vocab` → pulls each cell's peak in-domain checkpoint and evals ProofWriter + FOLIO
  (greedy). ~1 h.

Both are **resumable / idempotent** — safe to Ctrl-C and rerun; already-done evals are skipped.

## Ingest (AUTOMATIC — this is the important part, confirm it happened)
Both runners already write the per-box stats files inst1 reads:
- CF  → `registry/.../checkpoint/qwen3_1.7b_seeing_<A>_vocab_<col>/soft/seed1/cf_scores.json`
        (`{cf_overall, cf_committal, n, n_committal}`) + the table artifact `cf763_1.7b_vocab_table.json`.
- OOD → `.../soft/seed1/ood_scores.json` (`{proofwriter:{overall,committal,n}, folio:{...}}`)
        + raw `eval_rollouts/eval_ood_{proofwriter,folio}.jsonl` + `ood_eval_all.json`.

**After the run, verify all 15 cells got both files:**
```bash
region=eu-south-1; RC=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_proverqa_newprompt/checkpoint
for A in 1.7b 4b 8b 14b 32b; do for col in sft ladder opd; do
  b=qwen3_1.7b_seeing_${A}_vocab_${col}
  cf=$(aws s3 ls "$RC/$b/soft/seed1/cf_scores.json"  --region $region 2>/dev/null | wc -l)
  od=$(aws s3 ls "$RC/$b/soft/seed1/ood_scores.json" --region $region 2>/dev/null | wc -l)
  echo "$b  cf=$cf ood=$od"
done; done
```
Every line should read `cf=1 ood=1`. Paste any that don't (and the tail of logs/fill_vocab17b.log).

## GPU hygiene
- Confirm GPUs free first: `nvidia-smi --query-compute-apps=pid --format=csv,noheader` empty.
- On crash, kill by exact PID: `nvidia-smi --query-compute-apps=pid --format=csv,noheader | sort -u | xargs -r kill -9`, then confirm ~0 MiB before relaunch. No broad pkill.
- Touches only the 15 vocab→1.7B boxes. Does not collide with inst3's boxes.

## Report back
Paste the `cf=1 ood=1` verification block + `cf763_1.7b_vocab_table.json` (or its S3 path).
