# ProntoQA main-table column — inst2 = teacher **14B**

GOAL: fill the ProntoQA column's **14B** rows: `{base, gold} × {sft, opd}` = **4 cells**.
Cells → registry `qwen3_prontoqa_indomain`: `qwen3_1.7b_seeing_14b_{base,gold}_{sft,opd}`.

Config is **identical to the ProverQA/PW runs** (8192 / temp 0.7 / 8-sample eval / 400-step save-50 /
forward-KL β0 / LoRA r64-α128 all-linear / --no-gold-filter / BARE_STMT=1). Only the dataset differs
(ProntoQA 1200-train / 300-test, gold FOL round-trips 100%). In-domain metric = ProntoQA; the runner
also computes OOD transfer to **ProverQA + ProofWriter** (FOLIO dropped). 14B-opd auto-gets `--gpu-mem 0.2`.

## Steps
```bash
cd /home/ubuntu/hantaoyu/opsd_autoformal
B=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal
# 1) pull canonical code + runner + ProntoQA data:
for f in run_iclr_table_pronto.sh gen.py opsd_train.py opsd_core/proverqa_collator.py eval.py build_iclr_stats.py trace_stats.py; do
  aws s3 cp "$B/$f" "$f" --region eu-south-1
done
for d in prontoqa_train.json prontoqa_test.json proverqa_test.json proofwriter_gold_test.json; do
  aws s3 cp "$B/data/$d" "data/$d" --region eu-south-1
done
chmod +x run_iclr_table_pronto.sh
# 2) sanity — expect gold->[--privileged][--tier 3], base->[][--hint opd]; OOD targets pq+pw:
bash -n run_iclr_table_pronto.sh && bash -c 'source <(sed -n "57,58p" run_iclr_table_pronto.sh); echo "gold:[$(genflag_for gold)|$(trainflag_for gold)] base:[$(genflag_for base)|$(trainflag_for base)]"'
grep -oE 'for spec in .*' run_iclr_table_pronto.sh
# 3) NIC — runner hardcodes NCCL_SOCKET_IFNAME=enp71s0. Confirm yours; edit line ~63 if different:
ip -o -4 addr show | awk '{print $2,$4}' | grep -v 127.0
# 4) all 8 GPUs free:
nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader
# 5) Launch driver — SFT (CD) first, THEN OPD (OPCD); resumable (done cells auto-skip):
DRIVE='ICLR_METHODS=sft bash run_iclr_table_pronto.sh 14b; ICLR_METHODS=opd bash run_iclr_table_pronto.sh 14b'
nohup bash -c "$DRIVE" > logs/pronto_inst2.log 2>&1 &
# 6) self-healing watchdog (relaunches the resumable driver until all 4 cells are in the registry):
CELLS="qwen3_1.7b_seeing_14b_base_sft qwen3_1.7b_seeing_14b_gold_sft qwen3_1.7b_seeing_14b_base_opd qwen3_1.7b_seeing_14b_gold_opd"
nohup bash -c '
  R='"$B"'/registry/qwen3_prontoqa_indomain/checkpoint
  for i in $(seq 1 40); do
    pgrep -f run_iclr_table_pronto.sh >/dev/null || bash -c "'"$DRIVE"'"
    d=1; for c in '"$CELLS"'; do aws s3 ls "$R/$c/soft/seed1/checkpoints/" --recursive --region eu-south-1 2>/dev/null | grep -q adapter_model || d=0; done
    [ $d = 1 ] && { echo "all 4 cells done"; break; }
    sleep 300
  done' > logs/pronto_wd_inst2.log 2>&1 &
# 7) watch:
tail -f logs/pronto_inst2.log
```
Done when: `aws s3 ls $B/registry/qwen3_prontoqa_indomain/checkpoint/ --region eu-south-1` shows all 4 `..._14b_..` cells.
