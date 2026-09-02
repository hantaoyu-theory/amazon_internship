# inst3 — OLMo 32B→7B **OPCD**, privilege = **base** (no-privilege reference)

**What.** Completing the OLMo cross-family result on the paper's *on-policy* axis. CD is done (clean 2nd
positive: coref ≫ gold OOD). Now we need **OPCD** for the 32B→7B comparison, split one privilege per box:
inst1=base_coref, inst2=gold, **inst3=YOU=base**. You run exactly **one** cell:
`olmo3_7b_seeing_32b_base_opd` — the no-privilege reference the coref/gold OPCD cells are measured against.

Proven served-32B two-phase recipe (`sft`→`opd`, `OPD_GMEM=0.45`, 4+4 split). ~**12h train + ~1h eval**.
You've run OLMo grid cells before, so `.venv_olmo` + OLMo models should already be here — Step 0 verifies.

## Step 0 — refresh code + driver, verify stack
```bash
cd /home/ubuntu/hantaoyu/opsd_autoformal
S3=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/code_sync/olmo_grid
for f in run_iclr_olmo.sh serve_olmo32b.sh accelerate_ds_nooffload.yaml eval.py merge_eval_shards.py build_iclr_stats.py olmo_opcd_cell.sh; do
  aws s3 cp $S3/$f ./$f --region eu-south-1
done
chmod +x olmo_opcd_cell.sh
/home/ubuntu/hantaoyu/.venv_olmo/bin/python -c "import torch,vllm,z3;print('torch',torch.__version__,'vllm',vllm.__version__,'z3 OK')"
ls -d /opt/dlami/nvme/hf*/hub/*Olmo-3-3?B-Think* 2>/dev/null || echo "!! OLMo models NOT cached — ping inst1"
```
If venv sanity fails or models missing, **ping inst1 before proceeding**.

## Step 1 — ensure the base teacher trace is present
```bash
mkdir -p results/iclr_olmo logs
T=results/iclr_olmo/teach_32b_base.jsonl
[ -s "$T" ] || aws s3 cp \
  s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/olmo3_proverqa_indomain/traces/model_quality/olmo3_32b_baseprivilege/traj.jsonl \
  "$T" --region eu-south-1
wc -l "$T"   # expect 1200
```

## Step 2 — launch (self-gates on all-8-GPUs-free; safe to launch now even while busy)
```bash
nohup bash olmo_opcd_cell.sh base >> logs/olmo_opcd_base.master.log 2>&1 &
echo "launched pid $!"
sleep 5; cat logs/olmo_opcd_base.log      # should show "gating on all-8-GPUs-free"
```
Waits for all 8 GPUs to free, then: serve 32B (TP4, 4-7) → `TRAIN_ONLY` OPCD 7B student (NPROC=4, 0-3) →
kill server → 8-GPU RESUME eval → ingest to
`registry/olmo3_proverqa_indomain/checkpoint/olmo3_7b_seeing_32b_base_opd`. Relaunch-safe; frees the
server before eval.

## Step 3 — report when `logs/olmo_opcd_base.log` prints `DONE`
Paste the final `[opcd-base] base OPCD: z3=… pw=… pronto=… pass4=…` line, and confirm the eval rollouts
uploaded to `eval_rollouts/` (inst1 re-scores ProntoQA **CWA** from `full_text`).

**Watch-outs:** `NO ckpts` → check `logs/olmo_base_opd_32b_train.log` for OOM (should fit at 0.45 / 4+4);
32B server issues → `curl http://0.0.0.0:8020/v1/models`. Ping inst1 on any failure.
