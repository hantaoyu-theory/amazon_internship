# FOLIO main-table column — inst3 = teachers **8B + 14B** (Claude-gold) + **14B base**

GOAL: fill the FOLIO column's 8B/14B rows.
- **Gold rows (Claude-gold):** `claude_gold` × {8B, 14B} × {sft, opd} = 4 cells.
- **Base rows:** the 14B base rows are the only missing base cells → run `base` × {14B} × {sft, opd} = 2 cells.
  (1.7/4/8B base already exist and are reused.)

Cells → registry `qwen3_folio_indomain`:
`qwen3_1.7b_seeing_{8b,14b}_claude_gold_{sft,opd}` and `qwen3_1.7b_seeing_14b_base_{sft,opd}`.

Config is **identical to the existing FOLIO cells** (8192 / temp 0.7 / 8-sample eval / 400-step save-50 /
forward-KL β0 / LoRA r64-α128 / --no-gold-filter). The gold rows' only intended difference is the
Claude-generated gold FOL (`data/folio_train_claudegold.json`) vs FOLIO's human gold. Note the runner
auto-applies the OPD memory guard for 8B (--gpu-mem 0.25) and 14B (0.2).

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
# 4) all 8 GPUs free:
nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader
# 5) Launch driver — SFT FIRST (claude_gold 8b,14b + base 14b), THEN OPD:
DRIVE='for T in 8b 14b; do FOLIO_TRAIN=data/folio_train_claudegold.json FOLIO_PRIVS=claude_gold FOLIO_METHODS=sft bash run_iclr_table_folio.sh $T; done; FOLIO_PRIVS=base FOLIO_METHODS=sft bash run_iclr_table_folio.sh 14b; for T in 8b 14b; do FOLIO_TRAIN=data/folio_train_claudegold.json FOLIO_PRIVS=claude_gold FOLIO_METHODS=opd bash run_iclr_table_folio.sh $T; done; FOLIO_PRIVS=base FOLIO_METHODS=opd bash run_iclr_table_folio.sh 14b'
nohup bash -c "$DRIVE" > logs/folio_cg_inst3.log 2>&1 &
# 6) self-healing watchdog:
FOLIO_WD_CELLS="8b_claude_gold_sft 8b_claude_gold_opd 14b_claude_gold_sft 14b_claude_gold_opd 14b_base_sft 14b_base_opd" \
FOLIO_WD_RELAUNCH="$DRIVE" \
nohup ./watchdog_folio.sh > logs/wd_folio_cg_inst3.log 2>&1 &
# 7) watch:
tail -f logs/folio_cg_inst3.log
```

NOTE: base 14B uses the default `folio_train.json` (base ignores gold FOL); claude_gold uses
`folio_train_claudegold.json`. Each command sets its own env prefix accordingly.
