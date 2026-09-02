# inst3 — OLMo **ProofWriter-native** OPCD, privilege = **base**

New experiment: OLMo-3-7B student ← **32B teacher, trained on ProofWriter** (in-domain), OOD = ProverQA + ProntoQA. One privilege per box: **inst1=∀-drop, inst2=gold, YOU (inst3)=base**. ∀-drop is the matched instruction (best privilege for ProofWriter in the Qwen runs). **Configs are IDENTICAL to the ProverQA-native OLMo OPCD run** — the driver uses `run_iclr_olmo_pw.sh`, a *data-only* clone of `run_iclr_olmo.sh` (same LoRA / MAXTOK 16384 / TEMP 0.7 / 8-sample / 400-step / save-50 / OPD_GMEM 0.45 / beta0 / --no-gold-filter). **Use the driver below — do not hand-roll a runner**, so all three boxes match exactly.

## Step 0 — refresh code + verify stack
```bash
cd /home/ubuntu/hantaoyu/opsd_autoformal
S3=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/code_sync/olmo_grid
for f in run_iclr_olmo_pw.sh olmo_pw_cell.sh run_iclr_olmo.sh serve_olmo32b.sh accelerate_ds_nooffload.yaml eval.py merge_eval_shards.py build_iclr_stats.py; do
  aws s3 cp $S3/$f ./$f --region eu-south-1
done
chmod +x olmo_pw_cell.sh run_iclr_olmo_pw.sh
/home/ubuntu/hantaoyu/.venv_olmo/bin/python -c "import torch,vllm,z3;print('torch',torch.__version__,'vllm',vllm.__version__,'z3 OK')"
ls -d /opt/dlami/nvme/hf*/hub/*Olmo-3-3?B-Think* 2>/dev/null || echo "!! OLMo models NOT cached — ping inst1"
ls -s data/proofwriter_gold_train.json data/proverqa_test.json data/prontoqa_test.json  # must all exist
```
If venv/models/data missing, ping inst1 before proceeding.

## Step 1 — launch (self-gates on all-8-GPUs-free; safe to launch now even while busy)
```bash
nohup bash olmo_pw_cell.sh base >> logs/olmo_pw_base.master.log 2>&1 &
echo "launched pid $!"; sleep 5; cat logs/olmo_pw_base.log   # should show "gating on all-8-GPUs-free"
```
It waits for your box to clear, then: **STAGE-0 gen 32B ProofWriter trace (8-GPU, ~1-2h)** → serve 32B TP4 (GPUs 4-7) + `TRAIN_ONLY` OPCD 7B student (NPROC=4, GPUs 0-3) → kill server → 8-GPU eval → ingest to `olmo3_proofwriter_indomain/checkpoint/olmo3_7b_seeing_32b_base_opd`. **~20h total** (gen + ~12h train + ~6h eval; OLMo-Think at 16384 is slow). Relaunch-safe.

## Step 2 — report when `logs/olmo_pw_base.log` prints `DONE`
Paste the `[pw-base] base PW-OPCD: in-domain(ProofWriter)=… OOD-ProverQA=… OOD-ProntoQA(OW)=…` line, and confirm eval rollouts uploaded to `eval_rollouts/` (inst1 re-scores ProntoQA **CWA** from `full_text` — the stored ProntoQA number is open-world).

**Watch-outs:** `NO ckpts` → check `logs/olmo_base_opd_32b_train.log` for OOM (fits at 0.45 / 4+4); 32B server issues → `curl http://0.0.0.0:8020/v1/models`. Ping inst1 on any failure.
