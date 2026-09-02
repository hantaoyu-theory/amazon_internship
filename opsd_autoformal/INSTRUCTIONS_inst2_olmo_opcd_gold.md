# inst2 — OLMo 32B→7B **OPCD**, privilege = **gold**

**What.** We're completing the OLMo cross-family result on the paper's *on-policy* axis. CD (off-policy)
is done and is a clean 2nd positive (coref ≫ gold OOD). Now we need **OPCD** for the same 32B→7B
comparison. **Work is split one privilege per box: inst1=base_coref, inst2=YOU=gold, inst3=base.**
You run exactly **one** cell: `olmo3_7b_seeing_32b_gold_opd`.

This is the proven served-32B two-phase recipe (same as the CD run that completed), just `sft`→`opd`
(+ `OPD_GMEM=0.45`, 4+4 GPU split). ~**12h train + ~1h eval**. You've run OLMo grid cells before, so
`.venv_olmo` + the OLMo models should already be here — Step 0 just verifies + refreshes.

## Step 0 — refresh code + driver, verify stack
```bash
cd /home/ubuntu/hantaoyu/opsd_autoformal
S3=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/code_sync/olmo_grid
for f in run_iclr_olmo.sh serve_olmo32b.sh accelerate_ds_nooffload.yaml eval.py merge_eval_shards.py build_iclr_stats.py olmo_opcd_cell.sh; do
  aws s3 cp $S3/$f ./$f --region eu-south-1
done
chmod +x olmo_opcd_cell.sh
# stack sanity (must print torch/vllm + "z3 OK"):
/home/ubuntu/hantaoyu/.venv_olmo/bin/python -c "import torch,vllm,z3;print('torch',torch.__version__,'vllm',vllm.__version__,'z3 OK')"
# OLMo models cached? (should list 32B-Think + 7B-Think under the hf cache)
ls -d /opt/dlami/nvme/hf*/hub/*Olmo-3-3?B-Think* 2>/dev/null || echo "!! OLMo models NOT cached — ping inst1"
```
If the venv sanity fails or models are missing, **ping inst1 before proceeding** (do not rebuild blindly).

## Step 1 — ensure the gold teacher trace is present
```bash
mkdir -p results/iclr_olmo logs
T=results/iclr_olmo/teach_32b_gold.jsonl
[ -s "$T" ] || aws s3 cp \
  s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/olmo3_proverqa_indomain/traces/model_quality/olmo3_32b_goldprivilege/traj.jsonl \
  "$T" --region eu-south-1
wc -l "$T"   # expect 1200
```

## Step 2 — launch (self-gates on all-8-GPUs-free; safe to launch now even while busy)
```bash
nohup bash olmo_opcd_cell.sh gold >> logs/olmo_opcd_gold.master.log 2>&1 &
echo "launched pid $!"
sleep 5; cat logs/olmo_opcd_gold.log      # should show "gating on all-8-GPUs-free"
```
It waits until your box's current jobs finish and all 8 GPUs free, then: serves 32B (TP4, GPUs 4-7) →
`TRAIN_ONLY` OPCD 7B student (NPROC=4, GPUs 0-3) → kills server → 8-GPU RESUME eval → ingests to
`registry/olmo3_proverqa_indomain/checkpoint/olmo3_7b_seeing_32b_gold_opd`. Relaunch-safe (skips if
ckpts/registry already exist), always frees the server before eval.

## Step 3 — report when `logs/olmo_opcd_gold.log` prints `DONE`
Paste the final `[opcd-gold] gold OPCD: z3=… pw=… pronto=… pass4=…` line. (Note: `pronto` in stats is
whatever eval.py stored — ProntoQA must be reported **CWA**; inst1 will re-score ProntoQA from the
uploaded rollout `full_text` if needed, so also confirm the eval rollouts uploaded to `eval_rollouts/`.)

**Watch-outs:** if train logs `NO ckpts`, check `logs/olmo_gold_opd_32b_train.log` for OOM (should fit at
OPD_GMEM=0.45 / 4+4). If the 32B server won't come up, `curl http://0.0.0.0:8020/v1/models`. Ping inst1
on any 0-checkpoint or server failure.
