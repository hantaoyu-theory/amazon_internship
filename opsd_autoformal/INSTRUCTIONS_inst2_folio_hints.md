# Overnight FOLIO hint run — inst2 = **base_xor** (XOR hint)

GOAL: 2 cells, FOLIO **in-domain**, **4B teacher**, `base_xor` privilege, **SFT + OPD**.
Lands in registry `qwen3_folio_indomain` as:
  - `qwen3_1.7b_seeing_4b_base_xor_sft`
  - `qwen3_1.7b_seeing_4b_base_xor_opd`

Config is **identical** to the existing FOLIO base/gold/vocab runs — only `--hint` differs
(train `folio_train.json` 1001 / test `folio_test.json` 203, Vampire-scored, 8192 budget, temp 0.7,
8 eval samples, 400 steps / save 50, forward-KL β0, LoRA r64/α128 all-linear). The `base_xor` hint =
the verbatim line **"You should translate XOR relationship into ⊕."** appended to the bare prompt,
wired at gen + collator + opsd_train + the FOLIO runner.

## Steps

```bash
cd /home/ubuntu/hantaoyu/opsd_autoformal

# 1) Pull the 4 updated code files from canonical S3 root (the FOLIO runner now has the hint cases in
#    genflag_for/trainflag_for — it did NOT before, so this pull is REQUIRED):
B=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal
for f in gen.py opsd_train.py opsd_core/proverqa_collator.py run_iclr_table_folio.sh watchdog_folio.sh; do
  aws s3 cp "$B/$f" "$f" --region eu-south-1
done
chmod +x run_iclr_table_folio.sh watchdog_folio.sh

# 2) Sanity — runner must recognize the hint (expect "--hint base_xor" on BOTH lines):
bash -c 'source <(sed -n "57,58p" run_iclr_table_folio.sh); genflag_for base_xor; trainflag_for base_xor'

# 3) NIC check — runner hardcodes NCCL_SOCKET_IFNAME=enp71s0 (line 63). Confirm yours matches:
ip -o -4 addr show | awk '{print $2,$4}' | grep -v 127.0
#   If your primary NIC is NOT enp71s0, edit line 63 of run_iclr_table_folio.sh to your NIC.

# 4) Make sure all 8 GPUs are FREE first (this run uses all 8; finish any current ProverQA cell):
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader

# 5) Launch (background):
FOLIO_PRIVS="base_xor" FOLIO_METHODS="sft opd" nohup ./run_iclr_table_folio.sh 4b \
  > logs/folio_base_xor_4b.log 2>&1 &

# 5b) Launch the SELF-HEALING WATCHDOG for YOUR cells (relaunches on DEAD/HANG/NCCL — resumable, skips
#     ingested cells; escalates OOM/WEDGED/CELL_FAIL to a Claude agent). MUST override both env vars or it
#     defaults to the wrong (gold/vocab) target set:
FOLIO_WD_CELLS="4b_base_xor_sft 4b_base_xor_opd" \
FOLIO_WD_RELAUNCH='FOLIO_PRIVS=base_xor FOLIO_METHODS="sft opd" bash run_iclr_table_folio.sh 4b' \
nohup ./watchdog_folio.sh > logs/wd_folio_base_xor.log 2>&1 &
#   (optional one-shot health check first: prepend WD_SELFTEST=1 and drop `nohup`/`&` — prints a verdict, changes nothing.)

# 6) Watch:
tail -f logs/folio_base_xor_4b.log
aws s3 ls $B/registry/qwen3_folio_indomain/checkpoint/qwen3_1.7b_seeing_4b_base_xor_sft/soft/seed1/ --region eu-south-1
```

Flow per cell: STAGE 0 gen teacher trace → train (sft, then opd) → eval all ckpts on FOLIO-203 →
Vampire peak-pick → ingest to S3. Resumable (a cell already in the registry is skipped).
