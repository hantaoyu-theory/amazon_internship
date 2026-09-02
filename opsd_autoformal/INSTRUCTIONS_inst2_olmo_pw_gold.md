# inst2 — OLMo **ProofWriter-native** OPCD, privilege = **gold** (canonical config-matched driver)

You've been asked to run the OLMo gold cell on ProofWriter. **To guarantee configs match the ProverQA-native OLMo OPCD run exactly** (LoRA / MAXTOK 16384 / TEMP 0.7 / 8-sample / 400-step / save-50 / OPD_GMEM 0.45 / beta0 / --no-gold-filter), **use this driver rather than hand-rolling** — `run_iclr_olmo_pw.sh` is a *data-only* clone of the exact runner (in-domain=ProofWriter, OOD=ProverQA+ProntoQA), so nothing but the dataset differs across inst1(∀-drop)/inst2(you=gold)/inst3(base).

## Step 0 — refresh code + verify stack
```bash
cd /home/ubuntu/hantaoyu/opsd_autoformal
S3=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/code_sync/olmo_grid
for f in run_iclr_olmo_pw.sh olmo_pw_cell.sh run_iclr_olmo.sh serve_olmo32b.sh accelerate_ds_nooffload.yaml eval.py merge_eval_shards.py build_iclr_stats.py; do
  aws s3 cp $S3/$f ./$f --region eu-south-1
done
chmod +x olmo_pw_cell.sh run_iclr_olmo_pw.sh
/home/ubuntu/hantaoyu/.venv_olmo/bin/python -c "import torch,vllm,z3;print('torch',torch.__version__,'vllm',vllm.__version__,'z3 OK')"
ls -s data/proofwriter_gold_train.json data/proverqa_test.json data/prontoqa_test.json  # gold needs proofwriter_gold_train (has gold_fol)
```

## Step 1 — launch (self-gates on all-8-GPUs-free)
```bash
nohup bash olmo_pw_cell.sh gold >> logs/olmo_pw_gold.master.log 2>&1 &
echo "launched pid $!"; sleep 5; cat logs/olmo_pw_gold.log
```
Flow: STAGE-0 gen 32B ProofWriter **gold** trace (`--privileged`, 8-GPU, ~1-2h) → serve 32B TP4 (4-7) + `TRAIN_ONLY` OPCD 7B student (NPROC=4, 0-3) → kill server → 8-GPU eval → ingest to `olmo3_proofwriter_indomain/checkpoint/olmo3_7b_seeing_32b_gold_opd`. ~20h total. Relaunch-safe.

## Step 2 — report
Paste the `[pw-gold] gold PW-OPCD: in-domain(ProofWriter)=… OOD-ProverQA=… OOD-ProntoQA(OW)=…` line; confirm eval rollouts uploaded (inst1 re-scores ProntoQA CWA).

**If you already started your own gold run:** please confirm it uses these exact constants (16384 / 400 steps / save-50 / OPD_GMEM 0.45 / LoRA r64-a128 all-linear / beta0 / --no-gold-filter, in-domain=ProofWriter, OOD=ProverQA+ProntoQA). If unsure, switch to `olmo_pw_cell.sh gold` for a guaranteed match. Ping inst1 with questions.
