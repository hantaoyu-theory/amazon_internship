# FOLIO main-table column — inst2 = teachers **1.7B + 4B** (Claude-gold)

GOAL: fill the FOLIO **gold** rows of the main table with **Claude-generated gold FOL** (NOT FOLIO's
noisy human gold). Run `claude_gold` × {1.7B, 4B} × {sft, opd}. `4b_claude_gold_sft` already exists →
the runner auto-skips it. The **base** (non-gold) FOLIO rows for 1.7/4B already exist and are reused —
you do **not** run base.

Cells → registry `qwen3_folio_indomain`: `qwen3_1.7b_seeing_{1.7b,4b}_claude_gold_{sft,opd}`.

Config is **identical to the existing FOLIO cells** (8192 / temp 0.7 / 8-sample eval / 400-step save-50 /
forward-KL β0 / LoRA r64-α128 / --no-gold-filter). The **only** intended difference vs a normal gold run
is that the gold FOL the teacher is conditioned on comes from `data/folio_train_claudegold.json`
(Claude-generated, 78.7% self-consistent) instead of FOLIO's human gold. Eval is standard `folio_test`
(student answers bare, Vampire-scored) — so the gold rows are eval-comparable to the base rows.

## Steps
```bash
cd /home/ubuntu/hantaoyu/opsd_autoformal
B=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal
# 1) pull canonical code + Claude-gold data + watchdog:
for f in run_iclr_table_folio.sh gen.py opsd_train.py opsd_core/proverqa_collator.py watchdog_folio.sh; do
  aws s3 cp "$B/$f" "$f" --region eu-south-1
done
aws s3 cp "$B/data/folio_train_claudegold.json" data/folio_train_claudegold.json --region eu-south-1
chmod +x run_iclr_table_folio.sh watchdog_folio.sh
# 2) sanity — expect "--privileged" then "--tier 3":
bash -c 'source <(sed -n "57,58p" run_iclr_table_folio.sh); genflag_for claude_gold; trainflag_for claude_gold'
# 3) NIC — runner hardcodes NCCL_SOCKET_IFNAME=enp71s0 (line ~63). Confirm yours matches; edit if not:
ip -o -4 addr show | awk '{print $2,$4}' | grep -v 127.0
# 4) all 8 GPUs free (8-way DeepSpeed):
nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader
# 5) Launch driver — SFT FIRST (both teachers), THEN OPD (resumable; 4b sft auto-skips):
DRIVE='for T in 1.7b 4b; do FOLIO_TRAIN=data/folio_train_claudegold.json FOLIO_PRIVS=claude_gold FOLIO_METHODS=sft bash run_iclr_table_folio.sh $T; done; for T in 1.7b 4b; do FOLIO_TRAIN=data/folio_train_claudegold.json FOLIO_PRIVS=claude_gold FOLIO_METHODS=opd bash run_iclr_table_folio.sh $T; done'
nohup bash -c "$DRIVE" > logs/folio_cg_inst2.log 2>&1 &
# 6) self-healing watchdog (relaunches the driver on crash/hang; resumable):
FOLIO_WD_CELLS="1.7b_claude_gold_sft 1.7b_claude_gold_opd 4b_claude_gold_opd" \
FOLIO_WD_RELAUNCH="$DRIVE" \
nohup ./watchdog_folio.sh > logs/wd_folio_cg_inst2.log 2>&1 &
# 7) watch:
tail -f logs/folio_cg_inst2.log
aws s3 ls $B/registry/qwen3_folio_indomain/checkpoint/qwen3_1.7b_seeing_1.7b_claude_gold_sft/soft/seed1/ --region eu-south-1
```
