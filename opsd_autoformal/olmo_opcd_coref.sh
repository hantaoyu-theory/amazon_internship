#!/bin/bash
# ============================================================================================
# inst1 share: OLMo 32B->7B **OPCD** (on-policy CD), privilege = base_coref (the coref instruction).
# On-policy counterpart to the CD table (coref-CD beat gold-CD OOD; does it hold on-policy?).
# Two-phase served-32B (per run_iclr_olmo.sh): serve 32B TP4 @ GPUs 4-7 + TRAIN_ONLY the 7B student
# OPCD on 0-3 (NPROC=4; student rolls out, served 32B scores the rollout tokens, forward-KL beta=0;
# OPD_GMEM=0.45 so the rollout engine has KV on the 4 teacher-free cards), then kill server and
# RESUME=1 the 8-GPU eval sweep + ingest. Config matches the CD run + the paper (BARE 16384 temp0.7
# 8-sample 400-step save-50 --no-gold-filter). Reuses teach_32b_base_coref.jsonl (no gen).
# GATED: waits for the Qwen base_complete grid (overnight_complete_grid.sh, ckpt_iclr_pronto_think)
# to finish and all 8 GPUs to free before touching them. Relaunch-safe.
#   nohup bash olmo_opcd_coref.sh >> logs/olmo_opcd_coref.master.log 2>&1 &
# ============================================================================================
set -u
cd /home/ubuntu/hantaoyu/opsd_autoformal
PRIV=base_coref
LOG=logs/olmo_opcd_coref.log
REG=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/olmo3_proverqa_indomain
CKROOT=/opt/dlami/nvme/ckpt_iclr_olmo
export ACC_CONFIG=accelerate_ds_nooffload.yaml   # DeepSpeed ZeRO-2 no-offload (torch-2.11 stack)
export OPD_GMEM=0.45                              # 4+4: student weights+KV on the 4 teacher-free cards
CELL=olmo3_7b_seeing_32b_${PRIV}_opd
in_reg(){ aws s3 ls "$REG/checkpoint/$CELL/soft/seed1/checkpoints/" --recursive --region eu-south-1 2>/dev/null | grep -q adapter_model; }
have_ckpt(){ ls -d "$CKROOT"/olmo_${PRIV}_opd_32b/checkpoint-* >/dev/null 2>&1; }
kill_server(){ ps -eo pid,args | grep '[a]pi_server.*Olmo-3-32B' | awk '{print $1}' | xargs -r kill 2>/dev/null; sleep 10; }
ts(){ date -u +%H:%M:%S; }
{
echo "[opcd-coref] ============ START $(date) — 32B->7B OPCD $PRIV ============"
in_reg && { echo "[opcd-coref] already ingested — nothing to do"; exit 0; }

# 1) GATE: wait for the Qwen grid to finish AND all 8 GPUs to free (grid ~5h). 12h backstop.
echo "[opcd-coref] gating on Qwen base_complete grid + free GPUs $(ts)"
for i in $(seq 1 720); do
  proc=$(pgrep -f 'overnight_complete_grid|ckpt_iclr_pronto_think|iclr_base_complete' 2>/dev/null | head -1)
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>5000{c++} END{print c+0}')
  [ -z "$proc" ] && [ "$busy" -eq 0 ] && break
  sleep 60
done
sleep 15
echo "[opcd-coref] GPUs mem-used: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ') $(ts)"

# 2) TRAIN: serve 32B + TRAIN_ONLY OPCD (skip if ckpts already on nvme)
if ! have_ckpt; then
  echo "[opcd-coref] serving OLMo-3-32B (TP4 @ GPUs 4-7) $(ts)"
  bash serve_olmo32b.sh 2>&1 | tail -4
  curl -s --max-time 8 http://0.0.0.0:8020/v1/models 2>/dev/null | grep -q Olmo-3-32B-Think \
    || { echo "[opcd-coref] !! 32B server NOT up — abort"; kill_server; exit 1; }
  echo "[opcd-coref] ===== TRAIN_ONLY OPCD $PRIV (NPROC=4 GPUs 0-3, served 32B, OPD_GMEM=$OPD_GMEM) $(date) — ~12h ====="
  OLMO_TEACHER_URL=http://0.0.0.0:8020 TRAIN_ONLY=1 NPROC=4 TRAIN_GPUS=0,1,2,3 EVAL_GPUS=0,1,2,3 \
    ICLR_TEACHERS=32b ICLR_METHODS=opd bash run_iclr_olmo.sh "$PRIV" 2>&1 | tail -8
  have_ckpt && echo "[opcd-coref] trained OK ($(ls -d "$CKROOT"/olmo_${PRIV}_opd_32b/checkpoint-* 2>/dev/null | wc -l) ckpts) $(ts)" \
    || { echo "[opcd-coref] !! NO ckpts — see logs/olmo_${PRIV}_opd_32b_train.log"; kill_server; exit 1; }
fi

# 3) free server; 4) RESUME 8-GPU eval + ingest
echo "[opcd-coref] freeing 32B server before eval $(ts)"; kill_server
echo "[opcd-coref] ===== RESUME eval $PRIV (8 GPUs) $(date) ====="
RESUME=1 ICLR_TEACHERS=32b ICLR_METHODS=opd bash run_iclr_olmo.sh "$PRIV" 2>&1 | tail -10

# 5) report (Vampire z3/pw/pronto/pass4 — note: pronto is CWA per prontoqa-cwa rule; verify on read)
echo "[opcd-coref] ============ DONE $(date) ============"
aws s3 cp "$REG/checkpoint/$CELL/soft/seed1/stats.json" - --region eu-south-1 2>/dev/null | \
  python3 -c "import sys,json;d=json.load(sys.stdin);m=d['metrics'];print(f'[opcd-coref] $PRIV OPCD: z3={m[\"z3_acc\"]} pw={m[\"pw_acc\"]} pronto={m[\"pronto_acc\"]} pass4={m[\"pass4\"]}')" 2>/dev/null \
  || echo "[opcd-coref] no stats yet"
} >> "$LOG" 2>&1
