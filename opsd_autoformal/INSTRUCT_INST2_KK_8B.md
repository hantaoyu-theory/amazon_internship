# INST2 — Knights & Knaves: the 8B-teacher row (student=1.7B)

## What & why
We're replicating the ProverQA privilege findings on a NON-formalization reasoning task (knights &
knaves, direct-answer). inst1 is running the 1.7B- and 4B-teacher rows; **you run the 8B-teacher row.**
We cap the teacher at 8B (not 14/32B) because teacher and student shouldn't be too far apart — 8B is
the top of the useful range for a 1.7B student.

Your scope = 6 cells: student **1.7B**, teacher **8B**, privileges **{gold, base}**, methods
**{SFT, DPS(ladder), OPD}**. Ingests to registry `qwen3_kk_n5d4w3`.

## The task (context)
Student reads an NL knights/knaves puzzle and states who is a knight/knave (no FOL). Scored by exact
term-agnostic match (kk_task.py). gold privilege = teacher is shown the solution and rationalizes it;
base = teacher sees only the puzzle. All prompts are user-only (NO system message). Budget = 16384.

## Setup (once)
```bash
cd /home/ubuntu/hantaoyu/opsd_autoformal
source /home/ubuntu/hantaoyu/.venv/bin/activate      # your env (no reasoning_gym needed — data is pre-made)
export HF_HOME=/opt/dlami/nvme/hf
region=eu-south-1; B=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal
# code (the KK_TASK gate lives in gen/eval/opsd_train/collator; kk_task.py has prompts+scorer)
aws s3 cp $B/run_kk_tables.sh . --region $region
aws s3 cp $B/kk_task.py . --region $region
aws s3 cp $B/gen.py . --region $region
aws s3 cp $B/eval.py . --region $region
aws s3 cp $B/opsd_train.py . --region $region
aws s3 cp $B/train_common.py . --region $region
aws s3 cp $B/prompts_opsd_style.py . --region $region
aws s3 cp $B/accelerate.yaml . --region $region
aws s3 cp $B/accelerate_single.yaml . --region $region
aws s3 sync $B/core core --region $region
aws s3 sync $B/opsd_core opsd_core --region $region     # <-- collator with the KK gate
aws s3 cp $B/data/kk_train.json data/kk_train.json --region $region
aws s3 cp $B/data/kk_test.json  data/kk_test.json  --region $region
chmod +x run_kk_tables.sh
mkdir -p logs results/kk
```

## Run (8B-teacher row only — uses all 8 GPUs)
```bash
nohup env KK_AUTHORS=8b bash run_kk_tables.sh > logs/kk_8b.log 2>&1 &
```
`KK_AUTHORS=8b` makes the runner loop only the 8B teacher (skips 1.7b/4b, which inst1 owns). It will,
for each of {gold, base}:
1. gen the 8B author trace on TRAIN (privileged / base), + the 1.7B ladder trace + C1/C2 on TEST,
2. train SFT (soft-KL on author trace) → DPS (soft-KL on ladder trace) → OPD (on-policy, 8B teacher scores),
3. eval every checkpoint on `data/kk_test.json` (temp 0, max-new 16384) and ingest peak to registry.

Timing: the 2 soft-KL cells (SFT/DPS) are fast (~20-35 min each); the 2 OPD cells do live 16k-token
rollouts with an 8B teacher colocated (gpu-mem auto-set to 0.3 for 8b) → ~2-3h each. Total ≈ 6-8h.

## KEY: 8B author traces don't exist yet — the runner generates them
inst1 only made 1.7b/4b author traces. The runner's gen phase will create the 8B ones itself (needs the
Qwen3-8B weights, which HF will pull). No reasoning_gym needed — the puzzle data is the static
kk_{train,test}.json you downloaded.

## Ingest (AUTOMATIC — confirm)
Ingests peak z3(=exact-match acc) + adapters to `qwen3_kk_n5d4w3/checkpoint/qwen3_1.7b_seeing_8b_{gold,base}_{sft,ladder,opd}/soft/seed1/`.
Verify at the end:
```bash
region=eu-south-1; RC=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_kk_n5d4w3/checkpoint
for PRIV in gold base; do for col in sft ladder opd; do
  b=qwen3_1.7b_seeing_8b_${PRIV}_${col}
  echo "$b -> $(aws s3 cp $RC/$b/soft/seed1/eval_scores.json - --region $region 2>/dev/null | python3 -c 'import json,sys;print(json.load(sys.stdin).get("peak"))' 2>/dev/null)"
done; done
```
Expect 6 non-empty peaks.

## GPU hygiene (inst1 is on a SEPARATE box — no sharing, no coordination)
- GPUs free before launch: `nvidia-smi --query-compute-apps=pid --format=csv,noheader` empty.
- On crash, kill by exact PID: `nvidia-smi --query-compute-apps=pid --format=csv,noheader | sort -u | xargs -r kill -9`; confirm ~0 MiB before relaunch. No broad pkill.
- If the 8B-teacher OPD OOMs, the gpu-mem is already 0.3; if it still OOMs, drop to 0.25 in run_kk_tables.sh (the `[ "$A" = 8b ] && GMEM=0.3` line).

## Report back
Paste the 6-peak verification block + tail of logs/kk_8b.log. Also report C1 (8B+gold teacher accuracy on
TEST) — it's `results/kk/kk_c1_8b_gold.jsonl`; score with:
`python3 -c "import json,kk_task; r=[json.loads(l) for l in open('results/kk/kk_c1_8b_gold.jsonl')]; print(round(100*sum(kk_task.score(x['full_text'],x['gold_answer'])[0] for x in r)/len(r),1))"`
inst1 needs the 8B row to complete the KK table (teachers 1.7b/4b/8b × {gold,base} × {sft,dps,opd}).
