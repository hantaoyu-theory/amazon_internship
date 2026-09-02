#!/bin/bash
# ============================================================================================
# OLMo 32B->7B distillation, CD (soft-KL off-policy) only, privileges {base, gold}.
# Two-phase served-32B (per run_iclr_olmo.sh): serve 32B on GPUs 4-7 (TP4) + TRAIN_ONLY the 7B student
# on 0-3 (NPROC=4, top-K forward-KL against the served teacher over the STATIC trace), then kill the
# server and RESUME=1 the 8-GPU eval sweep + ingest. Static traces teach_32b_{base,gold}.jsonl (1200
# rows each) already exist -> STAGE 0 reuses them (no gen, no GPU collision with the server on 4-7).
# Config IDENTICAL to the runner: BARE_STMT=1 / 16384 / temp 0.7 / 8-sample / 400 steps save-50 /
# beta 0 / --no-gold-filter / LoRA q,k,v,o,gate,up,down. Cells olmo3_7b_seeing_32b_{base,gold}_sft.
# Relaunch-safe: skips cells already in the registry, skips training cells that have nvme ckpts,
# and ALWAYS frees the server before eval. Waits for the 7B teacher-trace follow-on / GPUs first.
#   nohup bash overnight_olmo_32b_cd.sh >> logs/olmo32cd.master.log 2>&1 &
# ============================================================================================
set -u
cd /home/ubuntu/hantaoyu/opsd_autoformal
LOG=logs/olmo32cd.log
REG=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/olmo3_proverqa_indomain
CKROOT=/opt/dlami/nvme/ckpt_iclr_olmo
# accelerate.yaml (DeepSpeed ZeRO-2 + CPU-Adam offload) is BROKEN on this torch-2.11 stack
# ("Cannot access data pointer" in cpu_adam.step). Plain DDP (accelerate_ddp.yaml) trips the OTHER wall:
# the student loads with device_map='auto' (trl default), which DDP rejects but DeepSpeed tolerates
# (why the Aug-18 coref cell worked). So: keep DeepSpeed ZeRO-2 but drop the (broken, pointless-for-LoRA)
# CPU optimizer offload -> accelerate_ds_nooffload.yaml. run_iclr_olmo.sh honors $ACC_CONFIG.
export ACC_CONFIG=accelerate_ds_nooffload.yaml
in_reg(){ aws s3 ls "$REG/checkpoint/olmo3_7b_seeing_32b_${1}_sft/soft/seed1/checkpoints/" --recursive --region eu-south-1 2>/dev/null | grep -q adapter_model; }
have_ckpt(){ ls -d "$CKROOT"/olmo_${1}_sft_32b/checkpoint-* >/dev/null 2>&1; }
kill_server(){ ps -eo pid,args | grep '[a]pi_server.*Olmo-3-32B' | awk '{print $1}' | xargs -r kill 2>/dev/null; sleep 10; }
{
echo "[olmo32cd] ================= START $(date) — 32B->7B base+gold CD ================="

# 1) wait for the 7B teacher-trace follow-on + real GPU availability
echo "[olmo32cd] waiting for 7B follow-on table / GPUs to free..."
for i in $(seq 1 300); do
  [ "$(python3 -c "import json;print(len(json.load(open('results/olmo_full_table.json'))))" 2>/dev/null || echo 0)" -ge 5 ] && break
  sleep 30
done
# gate on the TRAIN cards (GPUs 0-3) only — ignore 4-7 where our own 32B server runs (else a relaunch
# with the server already up would wait forever).
for i in $(seq 1 150); do
  busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$1<4 && $2>10000{c++} END{print c+0}')
  running=$(ps -eo args | grep -cE '[g]en\.py.*Olmo' || true)
  [ "$busy" -eq 0 ] && [ "$running" -eq 0 ] && break
  sleep 20
done
sleep 15
echo "[olmo32cd] GPUs mem-used: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"

# 2) which cells still need doing
NEED=""
for P in base gold; do if in_reg "$P"; then echo "[olmo32cd] $P already in registry, skip"; else NEED="$NEED $P"; fi; done
NEED=$(echo $NEED | xargs)
[ -z "$NEED" ] && { echo "[olmo32cd] both cells already ingested — nothing to do $(date)"; exit 0; }
echo "[olmo32cd] need: $NEED"

# 3) TRAIN phase — serve 32B + TRAIN_ONLY each cell lacking nvme ckpts
TRAIN_NEED=""
for P in $NEED; do if have_ckpt "$P"; then echo "[olmo32cd] $P already has nvme ckpts, skip train"; else TRAIN_NEED="$TRAIN_NEED $P"; fi; done
TRAIN_NEED=$(echo $TRAIN_NEED | xargs)
if [ -n "$TRAIN_NEED" ]; then
  echo "[olmo32cd] serving OLMo-3-32B teacher (TP4 @ GPUs 4-7) $(date)"
  bash serve_olmo32b.sh 2>&1 | tail -4
  curl -s --max-time 8 http://0.0.0.0:8020/v1/models 2>/dev/null | grep -q Olmo-3-32B-Think || { echo "[olmo32cd] !! 32B server NOT up — abort"; kill_server; exit 1; }
  for P in $TRAIN_NEED; do
    echo "[olmo32cd] ===== TRAIN_ONLY $P (7B student, NPROC=4 GPUs 0-3, served 32B) $(date) ====="
    OLMO_TEACHER_URL=http://0.0.0.0:8020 TRAIN_ONLY=1 NPROC=4 TRAIN_GPUS=0,1,2,3 EVAL_GPUS=0,1,2,3 \
      ICLR_TEACHERS=32b ICLR_METHODS=sft bash run_iclr_olmo.sh "$P" 2>&1 | tail -6
    have_ckpt "$P" && echo "[olmo32cd] $P trained OK ($(ls -d "$CKROOT"/olmo_${P}_sft_32b/checkpoint-* 2>/dev/null | wc -l) ckpts)" || echo "[olmo32cd] !! $P training produced NO ckpts — see logs/olmo_${P}_sft_32b_train.log"
  done
fi

# 4) ALWAYS free the server before eval (covers relaunch-after-train-crash leaving it up)
echo "[olmo32cd] ensuring 32B server is down before the 8-GPU eval sweep $(date)"; kill_server

# 5) EVAL phase — RESUME=1, all 8 GPUs, per cell -> ingest to registry
for P in $NEED; do
  if in_reg "$P"; then echo "[olmo32cd] $P already ingested, skip eval"; continue; fi
  have_ckpt "$P" || { echo "[olmo32cd] !! $P has no ckpts to eval, skip"; continue; }
  echo "[olmo32cd] ===== RESUME eval $P (8 GPUs) $(date) ====="
  RESUME=1 ICLR_TEACHERS=32b ICLR_METHODS=sft bash run_iclr_olmo.sh "$P" 2>&1 | tail -8
done

# 6) report
echo "[olmo32cd] ================= DONE $(date) — 32B->7B CD scores ================="
for P in base gold; do
  aws s3 cp "$REG/checkpoint/olmo3_7b_seeing_32b_${P}_sft/soft/seed1/stats.json" - --region eu-south-1 2>/dev/null | \
    python3 -c "import sys,json;d=json.load(sys.stdin);m=d['metrics'];print(f'[olmo32cd] $P: z3={m[\"z3_acc\"]} pw={m[\"pw_acc\"]} pronto={m[\"pronto_acc\"]} pass4={m[\"pass4\"]}')" 2>/dev/null || echo "[olmo32cd] $P: no stats yet"
done
} >> "$LOG" 2>&1
