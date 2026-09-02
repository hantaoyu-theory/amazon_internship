# INST3 — Re-run the two 32B-gold-OPD cells at ga1/400 (they were undertrained)

## What & why
The two `xB←32B+gold OPD` cells were trained at only **150 steps / grad-accum 8** — undertrained (peak
was at step 125, loss still descending). We DELETED them from the registry. Your job: retrain both at the
correct **grad-accum 1 / 400 steps** and ingest them back.

Cells to fill:
- `qwen3_1.7b_seeing_32b_gold_opd`  (1.7B student, 32B+gold teacher, OPSD)
- `qwen3_4b_seeing_32b_gold_opd`    (4B student, same)

Each is a **32B-teacher** OPSD run: single training process, the frozen 32B teacher is **sharded across all
8 GPUs via `device_map=auto`**, the student trains in that same process, and its colocate vLLM engine runs at
`gpu-mem 0.25` to coexist with the teacher shards. This is the proven `run_opsd_32bteacher_v2.sh` recipe
(the same objective that gave 14B-teacher OPSD = 77.0). It needs **all 8 GPUs**.

## Setup (once)
```bash
cd /home/ubuntu/hantaoyu/opsd_autoformal          # inst3's checkout
source /home/ubuntu/hantaoyu/.venv/bin/activate    # inst3's venv
export HF_HOME=/opt/dlami/nvme/hf

region=eu-south-1; B=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal
aws s3 cp $B/run_32b_gold_opd_inst3.sh . --region $region
aws s3 cp $B/run_opsd_32bteacher_v2.sh . --region $region
aws s3 cp $B/accelerate_single.yaml . --region $region
aws s3 cp $B/opsd_train.py . --region $region
aws s3 cp $B/eval.py . --region $region
aws s3 cp $B/train_common.py . --region $region
aws s3 cp $B/prompts_opsd_style.py . --region $region
aws s3 sync $B/core core --region $region
aws s3 cp $B/data/proverqa_train.json data/proverqa_train.json --region $region
aws s3 cp $B/data/proverqa_test.json  data/proverqa_test.json  --region $region
chmod +x run_32b_gold_opd_inst3.sh run_opsd_32bteacher_v2.sh
mkdir -p logs results/ab_opsd
```

## Run (both students, serial — one 8-GPU job at a time)
```bash
nohup ./run_32b_gold_opd_inst3.sh > logs/inst3_32b_gold_opd.log 2>&1 &
```
This does 1.7B first, then 4B. To run just one: `./run_32b_gold_opd_inst3.sh 4b`.

Each cell ≈ **1.5–2.5 h** (400 live-rollout OPSD steps with a device-map 32B teacher, + 8-ckpt eval).
Total ≈ 3–5 h for both.

## What it does per student
1. `run_opsd_32bteacher_v2.sh <S>` → trains `--tier 3 --grad-accum 1 --max-steps 400 --save-steps 50`
   (8 checkpoints), teacher `device_map=auto`, `gpu-mem 0.25`, then evals every checkpoint (temp 0,
   `--max-new 8192`, z3-scored `answer_correct`).
2. Ingests to `qwen3_<S>_seeing_32b_gold_opd/soft/seed1/`:
   - `eval_scores.json` (peak = best step's answer_correct, over the ≥300-row evals)
   - `checkpoints/checkpoint-*/adapter_model.safetensors` (+ adapter_config)
   It **wipes any stale content in the box first**, so re-running is safe/idempotent.
3. 2-attempt retry; anything still failing is written to `logs/inst3_32b_gold_opd.failures`.

## IMPORTANT coordination note (read before starting)
- inst1 has a **gated re-run of the 1.7B cell** waiting in the background (pid on inst1). To avoid a
  double-run, inst1 will **kill its gated 1.7B re-run the moment yours starts training** — so **you own
  both cells**. Just start the chain; inst1 handles the deconfliction. (If you'd rather only take the 4B
  cell, run `./run_32b_gold_opd_inst3.sh 4b` and tell inst1 to keep its 1.7B re-run.)
- These write only to the two boxes above + local `ckpt_ladder/` + `logs/` — they do NOT touch the
  base/vocab boxes inst1 is building.

## GPU hygiene (we've been bitten repeatedly)
- Needs all 8 GPUs free at launch. Check: `nvidia-smi --query-compute-apps=pid --format=csv,noheader`
  should be **empty** before you start.
- If a run dies, kill leftovers by **exact PID** before relaunching:
  `nvidia-smi --query-compute-apps=pid --format=csv,noheader | sort -u | xargs -r kill -9`
  then confirm `nvidia-smi` shows ~0 MiB used. Never use a broad `pkill` compound.
- The 32B teacher load + first vLLM warmup takes a few minutes; GPUs at low util during that window is
  normal. Confirm it's stepping with:
  `grep -oE '[0-9]+/400' logs/opsd_1.7bstu_gold_teacher32b_v2_train.log | tail -1`

## Report back
Paste the two `eval_scores.json` peaks (or the per-step z3 lines the runner prints), e.g.
`qwen3_1.7b_seeing_32b_gold_opd peak=XX.X`, `qwen3_4b_seeing_32b_gold_opd peak=XX.X`. inst1 needs the peak
+ per-step curve for the master table. For reference, the deleted undertrained values were 60.0 (1.7B) and
75.0 (4B) — the proper ga1/400 runs should land at or above those (the 14B-teacher analogs are ~77/84.7).
