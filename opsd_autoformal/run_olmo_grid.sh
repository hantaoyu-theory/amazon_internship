#!/bin/bash
# ============================================================================================
# GENERALIZED OLMo grid driver — run any subset of the 28-cell grid on one 8-GPU box.
#   PRIVS   x  TEACHERS(7b,32b)  x  METHODS(sft=CD, opd=OPCD)
#
#   PRIVS="base_syntax base_xor" TEACHERS="7b 32b" METHODS="sft opd" bash run_olmo_grid.sh   # inst3
#   PRIVS="base_fadrop base_fascope" ...                                                     # inst2
#   PRIVS="gold base_coref base"     ...                                                     # this box
#
# 7b teacher = colocated self on all 8 GPUs (NO server). 32b teacher = SERVED (TP4 on GPUs 4-7,
# student trains NPROC=4 on 0-3, then eval uses all 8). Config byte-matched to run_iclr_olmo.sh:
# BARE_STMT=1 / 16384 / temp 0.7 / 8-sample / 400 steps save-50 / beta 0 / --no-gold-filter /
# LoRA q,k,v,o,gate,up,down. CRITICAL: exports ACC_CONFIG=accelerate_ds_nooffload.yaml because
# accelerate.yaml (DeepSpeed CPU-Adam offload) crashes on this torch-2.11 stack ("Cannot access
# data pointer"); no-offload keeps DeepSpeed ZeRO-2 (device_map='auto' tolerated) with the optimizer
# on-GPU (LoRA states are tiny). Relaunch-safe: skips cells already in the registry, skips training
# cells that already have nvme ckpts, and always frees the 32B server before the 8-GPU eval phase.
#
# Progress log: logs/olmo_grid_<privs>.log
# ============================================================================================
set -u
cd "$(dirname "$0")"
PRIVS="${PRIVS:?set PRIVS, e.g. PRIVS=\"base_syntax base_xor\"}"
TEACHERS="${TEACHERS:-7b 32b}"; METHODS="${METHODS:-sft opd}"
LOG="logs/olmo_grid_$(echo $PRIVS | tr ' ' '+').log"
REG=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/olmo3_proverqa_indomain
CKROOT=/opt/dlami/nvme/ckpt_iclr_olmo
export ACC_CONFIG=accelerate_ds_nooffload.yaml
# cell = olmo3_7b_seeing_<T>_<PRIV>_<M> ; nvme tag = olmo_<PRIV>_<M>_<T>
in_reg(){ aws s3 ls "$REG/checkpoint/olmo3_7b_seeing_${1}_${2}_${3}/soft/seed1/checkpoints/" --recursive --region eu-south-1 2>/dev/null | grep -q adapter_model; }
have_ckpt(){ ls -d "$CKROOT"/olmo_${2}_${3}_${1}/checkpoint-* >/dev/null 2>&1; }   # ($1=T $2=PRIV $3=M)
kill_server(){ ps -eo pid,args | grep '[a]pi_server.*Olmo-3-32B' | awk '{print $1}' | xargs -r kill 2>/dev/null; sleep 10; }
busy03(){ nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$1<4 && $2>10000{c++} END{print c+0}'; }
{
echo "[grid] ================= START $(date) — PRIVS='$PRIVS' TEACHERS='$TEACHERS' METHODS='$METHODS' ================="
# wait for the TRAIN cards (0-3) + no OLMo gen
for i in $(seq 1 240); do [ "$(busy03)" -eq 0 ] && ! ps -eo args | grep -q '[g]en\.py.*Olmo' && break; sleep 20; done
sleep 10; echo "[grid] GPUs: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"

# ---------- Phase A: 7b teacher = colocated self, all 8 GPUs, both methods per priv ----------
if echo " $TEACHERS " | grep -q ' 7b '; then
  for PRIV in $PRIVS; do
    ALLDONE=1; for M in $METHODS; do in_reg 7b "$PRIV" "$M" || ALLDONE=0; done
    [ "$ALLDONE" = 1 ] && { echo "[grid] 7b $PRIV all methods in registry, skip"; continue; }
    echo "[grid] ===== 7b $PRIV METHODS='$METHODS' (colocated 8-GPU) $(date) ====="
    ICLR_TEACHERS=7b ICLR_METHODS="$METHODS" NPROC=8 TRAIN_GPUS=0,1,2,3,4,5,6,7 EVAL_GPUS=0,1,2,3,4,5,6,7 \
      bash run_iclr_olmo.sh "$PRIV" 2>&1 | tail -6
  done
fi

# ---------- Phase B: 32b teacher = served (TP4 @ 4-7), train NPROC=4 @ 0-3, eval 8-GPU ----------
if echo " $TEACHERS " | grep -q ' 32b '; then
  # (B0) generate any missing 32b static traces (needed by CD / sft)
  if echo " $METHODS " | grep -q ' sft '; then
    for PRIV in $PRIVS; do
      f=results/iclr_olmo/teach_32b_${PRIV}.jsonl
      { [ -s "$f" ] && [ "$(wc -l <"$f")" -ge 1200 ]; } || { echo "[grid] gen 32b trace $PRIV $(date)"; GEN_ONLY=1 ICLR_TEACHERS=32b bash run_iclr_olmo.sh "$PRIV" 2>&1 | tail -3; }
    done
  fi
  # (B1) need any 32b training?
  NEEDTRAIN=0
  for PRIV in $PRIVS; do for M in $METHODS; do in_reg 32b "$PRIV" "$M" && continue; have_ckpt 32b "$PRIV" "$M" && continue; NEEDTRAIN=1; done; done
  if [ "$NEEDTRAIN" = 1 ]; then
    echo "[grid] serving OLMo-3-32B (TP4 @ 4-7) $(date)"; bash serve_olmo32b.sh 2>&1 | tail -3
    curl -s -m 8 http://0.0.0.0:8020/v1/models 2>/dev/null | grep -q Olmo-3-32B-Think || { echo "[grid] !! 32B server not up — abort"; kill_server; exit 1; }
    for PRIV in $PRIVS; do for M in $METHODS; do
      in_reg 32b "$PRIV" "$M" && { echo "[grid] 32b $PRIV $M ingested, skip train"; continue; }
      have_ckpt 32b "$PRIV" "$M" && { echo "[grid] 32b $PRIV $M has nvme ckpts, skip train"; continue; }
      GMEMV=""; [ "$M" = opd ] && GMEMV="OPD_GMEM=0.45"
      echo "[grid] ===== TRAIN_ONLY 32b $PRIV $M (served) $(date) ====="
      env $GMEMV OLMO_TEACHER_URL=http://0.0.0.0:8020 TRAIN_ONLY=1 NPROC=4 TRAIN_GPUS=0,1,2,3 EVAL_GPUS=0,1,2,3 \
        ICLR_TEACHERS=32b ICLR_METHODS="$M" bash run_iclr_olmo.sh "$PRIV" 2>&1 | tail -5
    done; done
  fi
  # (B2) always free the server before the 8-GPU eval sweep
  echo "[grid] freeing 32B server before eval $(date)"; kill_server
  # (B3) RESUME eval each 32b cell (uses nvme ckpts, all 8 GPUs, no server)
  for PRIV in $PRIVS; do for M in $METHODS; do
    in_reg 32b "$PRIV" "$M" && { echo "[grid] 32b $PRIV $M ingested, skip eval"; continue; }
    have_ckpt 32b "$PRIV" "$M" || { echo "[grid] 32b $PRIV $M no ckpts, skip"; continue; }
    echo "[grid] ===== RESUME eval 32b $PRIV $M (8-GPU) $(date) ====="
    RESUME=1 ICLR_TEACHERS=32b ICLR_METHODS="$M" bash run_iclr_olmo.sh "$PRIV" 2>&1 | tail -6
  done; done
fi
echo "[grid] ================= DONE $(date) — PRIVS='$PRIVS' ================="
} >> "$LOG" 2>&1
