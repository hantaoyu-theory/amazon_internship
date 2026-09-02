# INST3 — Fill CF + OOD for the straggler cells (Part B)

## What & why
A handful of cells across the 6 tables are missing eval metrics. Your job: fill them and **ingest into the
per-box stats files** (cf_scores.json / ood_scores.json) so inst1's table build picks them up. All cells are
already trained (adapters exist) — this is **eval-only, no training**.

Your 5 straggler cells:
| cell | needs |
|---|---|
| `qwen3_1.7b_seeing_1.7b_base_{sft,ladder,opd}` (base→1.7B self-row, 3 cells) | **CF** (OOD already done) |
| `qwen3_1.7b_seeing_32b_gold_opd` | **CF + OOD** (freshly retrained ga1/400 adapter, peak step 400) |
| `qwen3_4b_seeing_32b_gold_opd`   | **CF + OOD** (freshly retrained ga1/400 adapter, peak step 400) |

## Setup (once)
```bash
cd /home/ubuntu/hantaoyu/opsd_autoformal
source /home/ubuntu/hantaoyu/.venv/bin/activate      # your env
export HF_HOME=/opt/dlami/nvme/hf
region=eu-south-1; B=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal
aws s3 cp $B/run_cf_table.sh . --region $region       # updated: default authors include 1.7b self-row
aws s3 cp $B/run_ood_eval.sh . --region $region
aws s3 cp $B/gen.py . --region $region
aws s3 cp $B/eval.py . --region $region
aws s3 cp $B/prompts_opsd_style.py . --region $region
aws s3 cp $B/train_common.py . --region $region
aws s3 sync $B/core core --region $region
aws s3 cp $B/data/proverqa_cf_final.json     data/proverqa_cf_final.json     --region $region
aws s3 cp $B/data/proofwriter_gold_test.json data/proofwriter_gold_test.json --region $region
aws s3 cp $B/data/folio_test.json            data/folio_test.json            --region $region
chmod +x run_cf_table.sh run_ood_eval.sh
mkdir -p logs results
```

## Run
The runners are **table-scoped and idempotent**: they skip every cell that already has results and only run
the missing ones. So you run them on the parent tables and they'll touch only YOUR stragglers:

```bash
nohup bash -c '
  # (1) base->1.7b self-row CF: run_cf_table on 1.7b base; 4b/8b/14b/32b already have CF -> skipped,
  #     only the 1.7b self-row (sft/ladder/opd) actually runs.
  ./run_cf_table.sh 1.7b base &&
  # (2) gold->1.7b : only 32b-opd missing CF+OOD -> everything else skipped
  ./run_cf_table.sh 1.7b gold &&
  ./run_ood_eval.sh 1.7b gold &&
  # (3) gold->4b   : only 32b-opd missing CF+OOD -> everything else skipped
  ./run_cf_table.sh 4b gold &&
  ./run_ood_eval.sh 4b gold
' > logs/fill_stragglers.log 2>&1 &
```
Total ≈ 1–1.5 h (most cells skip instantly; only ~5 actually eval). The 32B-gold-opd cells use the fresh
ga1/400 adapter automatically — the runner reads `peak_step` (=400) from eval_scores.json.

NOTE: base→1.7B self-row needs its CF gen traces (C1 = 1.7B+base on CF, C2 = 1.7B base seeing that trace);
`run_cf_table.sh 1.7b base` generates them if missing. base→1.7b self-row OOD is already done, so no OOD run
needed for it.

## Ingest (AUTOMATIC — confirm it happened)
Both runners write per-box `cf_scores.json` / `ood_scores.json` + update the table artifacts
(`cf763_1.7b_base_table.json`, `cf763_1.7b_table.json`, `cf763_4b_table.json`, `ood_eval_all.json`).

**Verify your 5 cells:**
```bash
region=eu-south-1; RC=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_proverqa_newprompt/checkpoint
for b in qwen3_1.7b_seeing_1.7b_base_sft qwen3_1.7b_seeing_1.7b_base_ladder qwen3_1.7b_seeing_1.7b_base_opd; do
  echo "$b cf=$(aws s3 ls $RC/$b/soft/seed1/cf_scores.json --region $region 2>/dev/null|wc -l)"; done
for b in qwen3_1.7b_seeing_32b_gold_opd qwen3_4b_seeing_32b_gold_opd; do
  echo "$b cf=$(aws s3 ls $RC/$b/soft/seed1/cf_scores.json --region $region 2>/dev/null|wc -l) ood=$(aws s3 ls $RC/$b/soft/seed1/ood_scores.json --region $region 2>/dev/null|wc -l)"; done
```
Expect: 3 base-self cells `cf=1`; 2 gold-32b cells `cf=1 ood=1`. Paste this + tail of logs/fill_stragglers.log.

## GPU hygiene
- GPUs free before launch: `nvidia-smi --query-compute-apps=pid --format=csv,noheader` empty.
- On crash, kill by exact PID: `nvidia-smi --query-compute-apps=pid --format=csv,noheader | sort -u | xargs -r kill -9`. No broad pkill.
- inst2 is on a SEPARATE machine (independent 8 GPUs) — no GPU sharing, no coordination needed. Launch
  immediately; you don't wait on inst2.

## Report back
Paste the verification block. inst1 needs cf_overall/committal for the 3 base-self cells and cf+pw+folio for
the 2 gold-32b cells to complete all 6 tables.
```
