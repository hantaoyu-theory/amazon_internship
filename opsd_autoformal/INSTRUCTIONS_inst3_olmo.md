# OLMo-3 cross-family (inst3) — CORRECTED after the 32B OOM

**Status:** stack VALIDATED (transformers 4.57.6 / vllm 0.12.0 / trl 0.27.2 / torch 2.9.0+cu128; vllm
loads olmo3 on H100; 32B gen succeeded: 1200 rows, trace acc 63.5%, trunc 10.2%). Weights cached.

**Root cause of the earlier failure (corrected):** the runbook claimed "32B CD is easy — no teacher in
memory." **WRONG.** Our objective is soft-KL over the static trace tokens, which needs the teacher's
*logits* → the teacher must be RESIDENT even for CD. So 32b+sft loaded the 64 GB teacher + 14 GB student
= ~76.5 GB → OOM on all ranks. **32B is infeasible colocated for BOTH methods**, not just OPCD. The
runner (`run_iclr_olmo.sh`) is now fixed to require a served teacher for any 32B method.

## STEP A (DO FIRST) — 7B-self coref pair: the capability-free cross-family test
Teacher = student = OLMo-3-7B-Think colocates comfortably (no server, no sharding, validated stack). This
is the cell that answers the single-Qwen-1.7B-student reviewer concern (new family + new student, capability
-free). `base` (Δ reference) + `base_coref`, both methods = 4 cells:
```bash
cd /home/ubuntu/hantaoyu/opsd_autoformal
ICLR_TEACHERS=7b ICLR_METHODS="sft opd" bash run_iclr_olmo.sh base
ICLR_TEACHERS=7b ICLR_METHODS="sft opd" bash run_iclr_olmo.sh base_coref
```
→ `olmo3_proverqa_indomain/checkpoint/olmo3_7b_seeing_7b_{base,base_coref}_{sft,opd}` (+ OOD PW/FOLIO auto).
**Target result:** coref-OPCD pass⁴ > coref-CD pass⁴ on a new family + 7B student. That banks the
publishable cross-family result today.

## STEP B (BONUS, after A) — 32B teacher, SERVED, for BOTH CD and OPCD
32B can't colocate for either method, so serve it once and run both against it:
```bash
V=/home/ubuntu/hantaoyu/.venv_olmo/bin/python3
# (a) serve 32B on 2 GPUs (leave running):
CUDA_VISIBLE_DEVICES=6,7 $V -m vllm.entrypoints.openai.api_server \
  --model allenai/Olmo-3-32B-Think --tensor-parallel-size 2 --max-model-len 8192 --port 8020 &
#   wait: curl -s http://0.0.0.0:8020/v1/models | head -c 200
# (b) train 7B student on the other 6 GPUs — CD and OPCD both use the served teacher:
OLMO_TEACHER_URL=http://0.0.0.0:8020 NPROC=6 TRAIN_GPUS=0,1,2,3,4,5 \
  ICLR_TEACHERS=32b ICLR_METHODS="sft opd" bash run_iclr_olmo.sh base_coref
```
**CAVEATS:** (1) the served path for **CD/sft (static trace) is UNVERIFIED** — confirm opsd_train scores
static-trace tokens against `--teacher-url` (the `external_teacher_url` path, opsd_trainer.py:818), not
only on-policy rollouts. If it only supports on-policy, CD-served needs a code fix, or fall back to
`TEACHER_DEVICE_MAP=auto` at `NPROC=1` (~8× slower, single-process). OPCD-served is the intended path.
(2) **eval-GPU contention:** run_cell does train→eval in one pass wanting 8 GPUs while 2 serve — `kill %1`
the server after training so the eval sweep gets all 8. Token-id scoring is valid (7B & 32B share the
OLMo tokenizer, vocab 100278).

## Done / scoring
Vampire-score the pulled rollouts like the Qwen cells. Headline we want from STEP A: **coref-OPCD ≥
coref-CD** on OLMo (in-domain ProverQA + OOD PW) → claim-2 replicates cross-family, killing the
single-student concern. STEP B (32B) adds the capable-teacher / claim-1 dimension if the served path works.
