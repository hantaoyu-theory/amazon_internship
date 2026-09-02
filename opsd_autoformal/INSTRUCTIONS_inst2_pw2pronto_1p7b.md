# inst2 — ProofWriter→ProntoQA transfer (pair 4), **1.7B teacher cells only** (7 cells)

Completing the 6-pair OOD transfer table (`tab:ood-p4-opcd`). The only genuinely-missing pair is
**ProofWriter→ProntoQA** (21 OPD cells). I (inst1) am running the **4B+8B** teachers (14 cells) on my
free box; **you run the 1.7B teacher (7 cells).** This is **eval-only** (checkpoints already trained) —
eval the ProofWriter-source OPD adapters on ProntoQA, at the exact protocol block 3 used
(8192 / temp 0.7 / 8-sample / enforce-eager, CWA-scored). Uses the **main Qwen `.venv`** (not `.venv_olmo`).

## Step 0 — pull the pipeline + verify prereqs
```bash
cd /home/ubuntu/hantaoyu/opsd_autoformal
S3=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/code_sync/pw2pronto
for f in dl_pw2pronto.sh eval_pw2pronto.sh run_pw2pronto_1p7b.sh cwa_p4.py; do
  aws s3 cp $S3/$f ./$f --region eu-south-1
done
chmod +x dl_pw2pronto.sh eval_pw2pronto.sh run_pw2pronto_1p7b.sh
# prereqs (should all exist in the main repo):
ls -s data/prontoqa_test.json bin/vampire eval.py core/verify.py core/fol_to_tptp.py
/home/ubuntu/hantaoyu/.venv/bin/python -c "import vllm,z3; print('main venv OK', vllm.__version__)"
```
If `prontoqa_test.json` / `bin/vampire` / main venv are missing, ping inst1.

## Step 1 — run (needs all 8 GPUs; launch when your box is free)
```bash
nohup bash run_pw2pronto_1p7b.sh > logs/pw2pronto_1p7b.master.log 2>&1 &
echo "launched pid $!"; sleep 30; tail -5 logs/pw2pronto_1p7b.master.log
```
It does: **Stage A** download the 7 peak adapters (`qwen3_1.7b_seeing_1.7b_{base,gold,base_syntax,base_xor,base_fadrop,base_fascope,base_coref}_opd`) from `registry/qwen3_proofwriter_indomain` → `/opt/dlami/nvme/pw2pronto/`; **Stage B** eval each on `data/prontoqa_test.json` (8-GPU work-queue, `--enforce-eager`, resumable — skips any cell whose `results/eval_pw2pronto_<cell>.jsonl` already has 2400 rows); **Stage C** CWA-score each with `cwa_p4.py`. Qwen-1.7B at 8192 is fast — ~1–1.5h for all 7.

## Step 2 — report
When the master log prints `DONE`, paste the 7 `qwen3_1.7b_seeing_1.7b_<priv>_opd: CWA avg@8=… pass4=…` lines. Also confirm each `results/eval_pw2pronto_qwen3_1.7b_seeing_1.7b_<priv>_opd.jsonl` has 2400 rows and `difficulty=prontoqa` (sanity: it's the ProntoQA target). I'll assemble the full ProofWriter→ProntoQA block from your 7 + my 14.

**Note:** this is a *ProntoQA target* → scored **closed-world (CWA)**, matching the other ProntoQA-target blocks. Ping inst1 if any cell logs rows≠2400 or a gen failure.
