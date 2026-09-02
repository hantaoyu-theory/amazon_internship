# INST2 — Counterfactual-faithfulness eval for the 3 tables that don't have it yet

## What & why
We have accuracy tables for 5 (student × privilege) settings. Two already have the CF-faithfulness
column (gold/1.7B → `cf763_1.7b_table.json`, gold/4B → `cf763_4b_table.json`). **The other three
do NOT.** Your job: run the CF eval on those three so every displayed accuracy cell gets a matching
faithfulness number.

CF eval = re-score each trained model (and the two gen columns) on **763 verdict-flipping
counterfactuals** (`data/proverqa_cf_final.json`, 260 committal True/False). It's the un-gameable
faithful-translation metric: a premise/conclusion was negated and re-solved with z3, so a model that
only pattern-matches the answer fails, while a model that truly translates the (perturbed) NL passes.

## The 3 tables to fill (each = 1 command)
| # | student | privilege (teacher saw) | command |
|---|---------|-------------------------|---------|
| Table 2 | 1.7B | base (no gold)  | `./run_cf_table.sh 1.7b base` |
| Table 4 | 4B   | vocab            | `./run_cf_table.sh 4b vocab` |
| Table 5 | 4B   | base (no gold)  | `./run_cf_table.sh 4b base` |

Authors (rows) default to `4b 8b 14b 32b` — the exact rows in those tables. **Do NOT add a 1.7b author
row**; those cells are still training on inst1 and are not in the displayed tables yet.

## Setup (once)
```bash
cd /home/ubuntu/hantaoyu/opsd_autoformal        # or wherever you keep it
source /home/ubuntu/hantaoyu/.venv/bin/activate  # inst2's venv path
export HF_HOME=/opt/dlami/nvme/hf

# pull the latest code + CF data + scorers from S3
region=eu-south-1; B=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal
aws s3 cp $B/run_cf_table.sh . --region $region
aws s3 cp $B/gen.py . --region $region
aws s3 cp $B/eval.py . --region $region
aws s3 cp $B/prompts_opsd_style.py . --region $region
aws s3 cp $B/train_common.py . --region $region
aws s3 sync $B/core core --region $region
aws s3 cp $B/data/proverqa_cf_final.json data/proverqa_cf_final.json --region $region
chmod +x run_cf_table.sh
```

## Run (serial; each table needs all 8 GPUs)
```bash
mkdir -p logs
nohup ./run_cf_table.sh 1.7b base  > logs/cf_1.7b_base.log  2>&1
nohup ./run_cf_table.sh 4b   vocab > logs/cf_4b_vocab.log   2>&1
nohup ./run_cf_table.sh 4b   base  > logs/cf_4b_base.log    2>&1
```
Or chain them so you can walk away:
```bash
nohup bash -c './run_cf_table.sh 1.7b base && ./run_cf_table.sh 4b vocab && ./run_cf_table.sh 4b base' \
  > logs/cf_all3.log 2>&1 &
```

## What each run does (5 columns, all z3-scored vs the CF gold_answer)
- **C1 model-quality** = author-A **+ its privilege** generates on CF (gold→`--privileged`, vocab→`--hint vocab`, base→bare). Teacher's own faithfulness.
- **C2 base-after-seeing** = the untrained **student** re-derives while seeing A's C1 trace in context (`--hint ladder`).
- **C3 SFT** / **C4 DPS(ladder)** / **C5 OPD** = the trained student adapters, pulled at their **peak step**
  from the registry, eval'd **bare** (no privilege) on CF.

The runner reads each box's `peak_step` from `eval_scores.json` automatically, and tries both the
nested `soft/seed1/checkpoints/checkpoint-N/` and flat `soft/seed1/checkpoint-N/` paths — so it works
across old and new boxes. Temp 0 for the adapter evals, temp 0.7 for the C1/C2 gens, `--max-new 8192`,
BARE prompt (matches how the accuracy tables were produced).

## Outputs (auto-uploaded to S3 — no manual ingest)
- `s3://.../registry/qwen3_proverqa_newprompt/cf763_<student>_<priv>_table.json` — the 5-col table (this is the deliverable).
- Per box: `.../checkpoint/<box>/soft/seed1/cf_scores.json` (overall+committal) and the raw
  `.../eval_rollouts/eval_cf_<col>_<A>.jsonl`.
- Locally: `results/cf763_<student>_<priv>/`.

Each cell prints as `{overall, committal, n}`. `overall` = all 763; `committal` = the 260 True/False
(the un-gameable subset — this is the headline faithfulness number).

## Resumability & safety
- **Fully resumable**: re-running skips any C1/C2 trace with ≥743 rows and any adapter eval already in
  `results/cf763_<student>_<priv>/`. Safe to Ctrl-C and restart.
- If a box is missing on S3 or its peak adapter isn't uploaded, that cell prints
  `no peak_step ... skip` / `adapter ... skip` and the run continues (cell shows `null`). Tell inst1
  if you see skips — it means a checkpoint didn't ingest.
- **GPU hygiene** (we've been bitten by this): if a run dies, kill leftover engines by exact PID before
  relaunching — `nvidia-smi --query-compute-apps=pid --format=csv,noheader | xargs -r kill -9` and
  confirm `nvidia-smi` shows 0 MiB used before the next `./run_cf_table.sh`.

## Report back
Paste the three `cf763_<student>_<priv>_table.json` (or just the S3 paths). Overall + committal for all
non-null cells is what inst1 needs to complete the faithfulness half of the master matrix.

## Sanity check (optional, first run only)
After Table 2 finishes, `overall` for C2 (base-after-seeing) should be **high** (the model reads the
teacher trace in context) and C3 SFT should be the **lowest** faithfulness of the trained columns —
matching the gold tables' pattern. If C1 gold-teacher committal isn't ~90+, something's wrong with the
gen — ping inst1.
```
