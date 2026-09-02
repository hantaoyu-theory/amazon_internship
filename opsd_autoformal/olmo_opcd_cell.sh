#!/bin/bash
# ============================================================================================
# Generic OLMo 32B->7B **OPCD** (on-policy CD) driver — ONE privilege per box.
#   usage:  nohup bash olmo_opcd_cell.sh <PRIV> >> logs/olmo_opcd_<PRIV>.master.log 2>&1 &
#   PRIV in {base_coref, gold, base}   (inst1=base_coref, inst2=gold, inst3=base)
# On-policy counterpart to the CD cross-family table. Two-phase served-32B: serve 32B TP4 @ GPUs 4-7
# + TRAIN_ONLY the 7B student OPCD on 0-3 (NPROC=4; student rolls out, served 32B scores the rollout
# tokens, forward-KL beta=0, OPD_GMEM=0.45), then kill server and RESUME=1 the 8-GPU eval + ingest.
# Reuses results/iclr_olmo/teach_32b_<PRIV>.jsonl (no gen). Config matches CD run + paper
# (BARE 16384 / temp0.7 / 8-sample / 400-step save-50 / --no-gold-filter / LoRA q,k,v,o,gate,up,down).
# SELF-GATES: waits until ALL 8 GPUs are free before touching them (safe to launch while box is busy).
# Relaunch-safe: skips if already in registry / has nvme ckpts; always frees the server before eval.
# ============================================================================================
set -u
cd /home/ubuntu/hantaoyu/opsd_autoformal
PRIV="${1:?usage: olmo_opcd_cell.sh <base_coref|gold|base>}"
LOG=logs/olmo_opcd_${PRIV}.log
REG=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/olmo3_proverqa_indomain
CKROOT=/opt/dlami/nvme/ckpt_iclr_olmo
export ACC_CONFIG=accelerate_ds_nooffload.yaml
export OPD_GMEM=0.45
CELL=olmo3_7b_seeing_32b_${PRIV}_opd
TRACE=results/iclr_olmo/teach_32b_${PRIV}.jsonl
in_reg(){ aws s3 ls "$REG/checkpoint/$CELL/soft/seed1/checkpoints/" --recursive --region eu-south-1 2>/dev/null | grep -q adapter_model; }
have_ckpt(){ ls -d "$CKROOT"/olmo_${PRIV}_opd_32b/checkpoint-* >/dev/null 2>&1; }
kill_server(){ ps -eo pid,args | grep '[a]pi_server.*Olmo-3-32B' | awk '{print $1}' | xargs -r kill 2>/dev/null; sleep 10; }
ts(){ date -u +%H:%M:%S; }
{
echo "[opcd-$PRIV] ============ START $(date) — 32B->7B OPCD $PRIV ============"
in_reg && { echo "[opcd-$PRIV] already ingested — nothing to do"; exit 0; }
[ -s "$TRACE" ] || { echo "[opcd-$PRIV] !! missing $TRACE — pull it (see runbook) before launch"; exit 1; }

# 1) SELF-GATE: wait until ALL 8 GPUs are free (12h backstop)
echo "[opcd-$PRIV] gating on all-8-GPUs-free $(ts)"
for i in $(seq 1 720); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>5000{c++} END{print c+0}')
  [ "$busy" -eq 0 ] && break
  sleep 60
done
sleep 15
echo "[opcd-$PRIV] GPUs mem-used: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ') $(ts)"

# 2) TRAIN: serve 32B + TRAIN_ONLY OPCD (skip if ckpts already on nvme)
if ! have_ckpt; then
  echo "[opcd-$PRIV] serving OLMo-3-32B (TP4 @ GPUs 4-7) $(ts)"
  bash serve_olmo32b.sh 2>&1 | tail -4
  curl -s --max-time 8 http://0.0.0.0:8020/v1/models 2>/dev/null | grep -q Olmo-3-32B-Think \
    || { echo "[opcd-$PRIV] !! 32B server NOT up — abort"; kill_server; exit 1; }
  echo "[opcd-$PRIV] ===== TRAIN_ONLY OPCD $PRIV (NPROC=4 GPUs 0-3, served 32B, OPD_GMEM=$OPD_GMEM) $(date) — ~12h ====="
  OLMO_TEACHER_URL=http://0.0.0.0:8020 TRAIN_ONLY=1 NPROC=4 TRAIN_GPUS=0,1,2,3 EVAL_GPUS=0,1,2,3 \
    ICLR_TEACHERS=32b ICLR_METHODS=opd bash run_iclr_olmo.sh "$PRIV" 2>&1 | tail -8
  have_ckpt && echo "[opcd-$PRIV] trained OK ($(ls -d "$CKROOT"/olmo_${PRIV}_opd_32b/checkpoint-* 2>/dev/null | wc -l) ckpts) $(ts)" \
    || { echo "[opcd-$PRIV] !! NO ckpts — see logs/olmo_${PRIV}_opd_32b_train.log"; kill_server; exit 1; }
fi

# 3) free server; 4) RESUME 8-GPU eval + ingest
echo "[opcd-$PRIV] freeing 32B server before eval $(ts)"; kill_server
echo "[opcd-$PRIV] ===== RESUME eval $PRIV (8 GPUs) $(date) ====="
RESUME=1 ICLR_TEACHERS=32b ICLR_METHODS=opd bash run_iclr_olmo.sh "$PRIV" 2>&1 | tail -10

# 5) report
echo "[opcd-$PRIV] ============ DONE $(date) ============"
aws s3 cp "$REG/checkpoint/$CELL/soft/seed1/stats.json" - --region eu-south-1 2>/dev/null | \
  python3 -c "import sys,json;d=json.load(sys.stdin);m=d['metrics'];print(f'[opcd-$PRIV] $PRIV OPCD: z3={m[\"z3_acc\"]} pw={m[\"pw_acc\"]} pronto={m[\"pronto_acc\"]} pass4={m[\"pass4\"]}')" 2>/dev/null \
  || echo "[opcd-$PRIV] no stats yet"
} >> "$LOG" 2>&1
