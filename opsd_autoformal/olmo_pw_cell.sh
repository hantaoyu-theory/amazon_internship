#!/bin/bash
# ============================================================================================
# PW-NATIVE OLMo 32B->7B OPCD driver — ONE privilege per box.
#   usage: nohup bash olmo_pw_cell.sh <base_fadrop|gold|base> >> logs/olmo_pw_<priv>.master.log 2>&1 &
#   inst1=base_fadrop  inst2=gold  inst3=base
# ProofWriter-native: in-domain=ProofWriter; OOD=ProverQA(tag 'pw') + ProntoQA(tag 'pronto').
# Configs are IDENTICAL to the ProverQA-native OLMo OPCD run (run_iclr_olmo_pw.sh is a DATA-ONLY clone of
# run_iclr_olmo.sh: same LoRA / MAXTOK 16384 / TEMP 0.7 / NS 8 / STEPS 400 / SAVE 50 / beta0 / --no-gold-filter).
# FULL flow (traces do NOT pre-exist for PW): STAGE-0 gen 32B trace on ProofWriter (8-GPU) -> serve 32B TP4
# (GPUs 4-7) + TRAIN_ONLY OPCD 7B student (NPROC=4, GPUs 0-3, OPD_GMEM 0.45) -> kill server -> 8-GPU RESUME
# eval -> ingest to olmo3_proofwriter_indomain. SELF-GATES on all-8-GPUs-free. Relaunch-safe.
# ============================================================================================
set -u; cd /home/ubuntu/hantaoyu/opsd_autoformal
PRIV="${1:?usage: olmo_pw_cell.sh <base_fadrop|gold|base>}"
RUNNER=run_iclr_olmo_pw.sh
export ICLR_REG=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/olmo3_proofwriter_indomain
export ICLR_AB=results/iclr_olmo_pw
export ICLR_CKROOT=/opt/dlami/nvme/ckpt_iclr_olmo_pw
export ACC_CONFIG=accelerate_ds_nooffload.yaml
export OPD_GMEM=0.45
LOG=logs/olmo_pw_${PRIV}.log
CELL=olmo3_7b_seeing_32b_${PRIV}_opd
TRACE=$ICLR_AB/teach_32b_${PRIV}.jsonl
in_reg(){ aws s3 ls "$ICLR_REG/checkpoint/$CELL/soft/seed1/checkpoints/" --recursive --region eu-south-1 2>/dev/null | grep -q adapter_model; }
have_ckpt(){ ls -d "$ICLR_CKROOT"/olmo_${PRIV}_opd_32b/checkpoint-* >/dev/null 2>&1; }
have_trace(){ [ -s "$TRACE" ] && [ "$(wc -l < "$TRACE" 2>/dev/null)" -ge 1200 ]; }
kill_server(){ ps -eo pid,args | grep '[a]pi_server.*Olmo-3-32B' | awk '{print $1}' | xargs -r kill 2>/dev/null; sleep 10; }
ts(){ date -u +%H:%M:%S; }
{
echo "[pw-$PRIV] ====== START $(date) — PW-native OPCD $PRIV ======"
in_reg && { echo "[pw-$PRIV] already ingested — nothing to do"; exit 0; }
mkdir -p "$ICLR_AB" logs "$ICLR_CKROOT"

# 1) SELF-GATE: no OLMo runner/eval/train active AND all 8 GPUs free. Gating only on GPU-free is racy —
#    an in-flight ProverQA-native OLMo eval briefly frees all GPUs between its in-domain sweep and its OOD
#    launch, and a 60s poll could catch that gap and collide. So also require no run_iclr_olmo/eval.py/
#    opsd_train process (these are gone only when the prior OLMo run FULLY completes). 15h backstop.
echo "[pw-$PRIV] gating on (no run_iclr_olmo/eval.py/opsd_train) + all-8-GPUs-free $(ts)"
for i in $(seq 1 900); do
  proc=$(pgrep -f 'run_iclr_olmo|eval\.py|opsd_train\.py' 2>/dev/null | head -1)
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>5000{c++} END{print c+0}')
  [ -z "$proc" ] && [ "$busy" -eq 0 ] && break; sleep 60
done
sleep 15
echo "[pw-$PRIV] GPUs mem-used: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ') $(ts)"

# 2) STAGE-0: gen 32B teacher trace on ProofWriter (8-GPU) if missing
if ! have_ckpt && ! have_trace; then
  echo "[pw-$PRIV] STAGE-0: gen 32B ProofWriter teacher trace (8-GPU) $(date) — ~1-2h"
  GEN_ONLY=1 ICLR_TEACHERS=32b ICLR_METHODS=opd bash $RUNNER "$PRIV" 2>&1 | tail -6
  have_trace || { echo "[pw-$PRIV] !! trace gen FAILED ($TRACE) — see logs"; exit 1; }
  echo "[pw-$PRIV] trace ready ($(wc -l < "$TRACE") rows) $(ts)"
fi

# 3) TRAIN: serve 32B + TRAIN_ONLY OPCD (skip if ckpts on nvme)
if ! have_ckpt; then
  echo "[pw-$PRIV] serving OLMo-3-32B (TP4 @ GPUs 4-7) $(ts)"
  bash serve_olmo32b.sh 2>&1 | tail -4
  curl -s --max-time 8 http://0.0.0.0:8020/v1/models 2>/dev/null | grep -q Olmo-3-32B-Think \
    || { echo "[pw-$PRIV] !! 32B server NOT up — abort"; kill_server; exit 1; }
  echo "[pw-$PRIV] ===== TRAIN_ONLY OPCD $PRIV (NPROC=4 GPUs 0-3, served 32B, OPD_GMEM=$OPD_GMEM) $(date) — ~12h ====="
  OLMO_TEACHER_URL=http://0.0.0.0:8020 TRAIN_ONLY=1 NPROC=4 TRAIN_GPUS=0,1,2,3 EVAL_GPUS=0,1,2,3 \
    ICLR_TEACHERS=32b ICLR_METHODS=opd bash $RUNNER "$PRIV" 2>&1 | tail -8
  have_ckpt && echo "[pw-$PRIV] trained OK ($(ls -d "$ICLR_CKROOT"/olmo_${PRIV}_opd_32b/checkpoint-* 2>/dev/null | wc -l) ckpts) $(ts)" \
    || { echo "[pw-$PRIV] !! NO ckpts — see logs/olmo_${PRIV}_opd_32b_train.log"; kill_server; exit 1; }
fi

# 4) free server; 5) RESUME 8-GPU eval + ingest (~6h: OLMo-Think at 16384)
echo "[pw-$PRIV] freeing 32B server before eval $(ts)"; kill_server
echo "[pw-$PRIV] ===== RESUME eval $PRIV (8 GPUs) $(date) — in-domain ProofWriter + OOD ProverQA/ProntoQA ====="
RESUME=1 ICLR_TEACHERS=32b ICLR_METHODS=opd bash $RUNNER "$PRIV" 2>&1 | tail -10

# 6) report (pronto_acc is OPEN-WORLD in stats; re-score CWA from full_text when tabling)
echo "[pw-$PRIV] ====== DONE $(date) ======"
aws s3 cp "$ICLR_REG/checkpoint/$CELL/soft/seed1/stats.json" - --region eu-south-1 2>/dev/null | \
  python3 -c "import sys,json;m=json.load(sys.stdin)['metrics'];print(f'[pw-$PRIV] $PRIV PW-OPCD: in-domain(ProofWriter)={m[\"z3_acc\"]}/{m[\"pass4\"]}  OOD-ProverQA={m[\"pw_acc\"]}  OOD-ProntoQA(OW)={m[\"pronto_acc\"]}')" 2>/dev/null \
  || echo "[pw-$PRIV] no stats yet"
} >> "$LOG" 2>&1
