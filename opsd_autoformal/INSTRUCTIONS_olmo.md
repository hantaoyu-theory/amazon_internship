# OLMo-3 cross-family run — setup + launch (coref-only, 2nd family / 2nd student)

**Goal.** Kill the "single Qwen3-1.7B student" reviewer concern by replicating the CORE claim
**(OPCD transfers a formatting instruction better than CD)** on a *different family AND a larger
student*: base **OLMo-3-7B-Think** student, teachers **OLMo-3-{7B,32B}-Think**, **coref hint only**
(`base_coref`) + `base`, methods **CD (sft)** and **OPCD (opd)**. Protocol is byte-identical to
`run_iclr_table.sh` (BARE_STMT=1 / 8192 / temp 0.7 / 8-sample / 400-step save-50 / forward-KL β0 /
LoRA r64-α128 all-linear / --no-gold-filter). Runner: **`run_iclr_olmo.sh`** (already written).

**STACK VALIDATED (2026-08-18):** transformers 4.57.6 / vllm 0.12.0 / trl 0.27.2 / torch 2.9.0+cu128 —
vllm loads olmo3 on H100, 32B gen ran (trace acc 63.5%). The Gemma-style gate is CLEARED.

The 5 cells (Δ over base gives the claim):
| teacher | CD (sft) | OPCD (opd) |
|---|---|---|
| **7B (self)** | feasible (colocated, validated) | feasible (colocated) |
| **32B** | needs served teacher\* | needs served teacher\* |
| base (7B self) | one base cell for the Δ reference | |

\***CORRECTION (32B OOM'd):** the 64 GB 32B teacher can't colocate with the 7B student for EITHER method —
soft-KL CD ALSO loads the teacher's logits over the static trace (verified: 32b+sft OOM at ~76.5 GB), not
just OPCD. Both 32B methods need a served teacher (`OLMO_TEACHER_URL`); the CD-served path is UNVERIFIED.

The **7B-self coref CD-vs-OPCD** pair is the highest-value cell — capability-free, cross-family, and it
runs on the validated stack with no server. **Do it FIRST** — it alone answers the single-student
reviewer concern. 32B (served) adds the capable-teacher dimension after.

## Derisked already (do NOT re-investigate — verified 2026-08-17 from HF config/tokenizer/index)
- IDs: `allenai/Olmo-3-7B-Think`, `allenai/Olmo-3-32B-Think`. Both `Olmo3ForCausalLM`, `model_type=olmo3`.
- **Needs `transformers>=4.57.0`** (Olmo3 arch absent in our 4.56.2) → **isolated venv**, Qwen venv untouched.
- **No shared-code edits needed.** OLMo uses ChatML + `<think>` (thinking always-on; template pre-fills
  `<think>`). `enable_thinking=True` is **accepted-and-ignored** → `gen.py`/`eval.py`/collator run
  UNCHANGED, so the Qwen pipeline behavior is byte-identical (zero risk to Qwen runs).
- **LoRA targets identical:** OLMo-3-7B has exactly `q,k,v,o,gate,up,down`_proj → `--lora-targets` default works.
- **OPD token-id sharing works:** 7B & 32B share the tokenizer (both vocab **100278**), so a 32B teacher
  scoring a 7B student's rollout token-ids is valid (same requirement the Qwen path relies on).
- Tokenizer loads fine under 4.56.2 (arch-independent); EOS `<|endoftext|>`, pad `<|pad|>`.
- NOTE: OLMo's default chat template injects an Ai2 system prompt. Our BARE prompt sets its OWN system
  message, which overrides it — **verify** the rendered prompt in the smoke test (§2, step 4).

## 1. Build the isolated venv (CPU/network/disk — no GPU; safe alongside a running job, but heavy)
```bash
python3 -m venv /home/ubuntu/hantaoyu/.venv_olmo
source /home/ubuntu/hantaoyu/.venv_olmo/bin/activate
pip install --upgrade pip
pip install "transformers>=4.57.0" vllm            # latest vllm supports olmo3 (card pins no version)
pip install peft accelerate deepspeed              # match the Qwen venv's roles (LoRA / 8-way / cpu_adam)
pip install huggingface_hub sentencepiece safetensors
# repo deps used by gen/eval/train/scorer (import-check below will surface any missing):
pip install <whatever `python -c "import <mod>"` flags as missing>
deactivate
```
Then the runner auto-uses it (`OLMO_VENV` defaults to `/home/ubuntu/hantaoyu/.venv_olmo`).

## 2. Smoke test BEFORE any full run (needs 1–2 free GPUs). These are the UNTESTED assumptions.
```bash
V=/home/ubuntu/hantaoyu/.venv_olmo/bin/python3
# (1) transformers loads Olmo3 weights:
CUDA_VISIBLE_DEVICES=0 $V -c "from transformers import AutoModelForCausalLM as M; M.from_pretrained('allenai/Olmo-3-7B-Think', torch_dtype='bfloat16'); print('HF load OK')"
# (2) vllm serves olmo3 on H100 (THE stack risk — Gemma failed here):
CUDA_VISIBLE_DEVICES=0 $V -c "from vllm import LLM; LLM('allenai/Olmo-3-7B-Think', max_model_len=8192, gpu_memory_utilization=0.85); print('vLLM olmo3 OK')"
# (3) one-row gen produces a <think>…```fol``` block that extract_fol parses:
CUDA_VISIBLE_DEVICES=0 BARE_STMT=1 $V gen.py --model allenai/Olmo-3-7B-Think --data data/proverqa_train.json --n 4 --shard 0/1 --max-new 8192 --temperature 0.7 --tp 1 --gpu-mem 0.85 --hint base_coref --out /tmp/olmo_smoke.jsonl
$V trace_stats.py --traj /tmp/olmo_smoke.jsonl --model allenai/Olmo-3-7B-Think --max-new 8192 --out /tmp/olmo_smoke_stats.json   # expect nonzero fol-block rate
# (4) inspect the rendered prompt: confirm OUR BARE system message overrode OLMo's Ai2 default.
# (5) a 2-step OPCD train to confirm 7B-teacher + 7B-student + rollout fits at --gpu-mem 0.22:
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 SEED=1 ICLR_TEACHERS=7b ICLR_METHODS=opd \
  ICLR_CKROOT=/opt/dlami/nvme/ckpt_olmo_smoke bash -c 'sed "s/--max-steps \$STEPS/--max-steps 2/" run_iclr_olmo.sh > /tmp/rio.sh; bash /tmp/rio.sh base_coref'
# if step (5) OOMs, lower --gpu-mem (0.22 -> 0.18/0.15) in run_iclr_olmo.sh (GMEM line).
```

## 3. Launch (after smoke test passes)
```bash
cd /home/ubuntu/hantaoyu/opsd_autoformal
# base reference (7B self), CD+OPCD:
ICLR_TEACHERS=7b ICLR_METHODS="sft opd" bash run_iclr_olmo.sh base
# coref, 7B self (the key capability-free pair):
ICLR_TEACHERS=7b ICLR_METHODS="sft opd" bash run_iclr_olmo.sh base_coref
# coref, 32B teacher — CD only (OPCD refused; see served-teacher recipe below):
ICLR_TEACHERS=32b ICLR_METHODS=sft bash run_iclr_olmo.sh base_coref
```
Cells land in registry `olmo3_proverqa_indomain/checkpoint/olmo3_7b_seeing_{7b,32b}_{base,base_coref}_{sft,opd}`,
each with in-domain ProverQA + OOD ProofWriter/FOLIO rollouts (same pipeline as Qwen).

**32B OPCD (served teacher) — the one non-auto path:**
```bash
# GPUs 6,7: serve the 32B teacher
CUDA_VISIBLE_DEVICES=6,7 $V -m vllm.entrypoints.openai.api_server --model allenai/Olmo-3-32B-Think \
  --tensor-parallel-size 2 --max-model-len 8192 --port 8020 &
# GPUs 0-5: train the 7B student against the served teacher (opsd_train supports --teacher-url/--teacher-model)
#   pass: --teacher-url http://0.0.0.0:8020  --teacher-model allenai/Olmo-3-32B-Think   (drop --teacher-model-path)
# This branch is stubbed/refused in run_iclr_olmo.sh; wire it only after the colocated cells work.
```

## 4. Scoring / table
Vampire-score in-domain + OOD pass⁴ exactly like the Qwen cells (`vamp_score.py` on the pulled
rollouts). The result to show: **coref-OPCD pass⁴ > coref-CD pass⁴** on OLMo (in-domain ProverQA and
OOD ProofWriter), Δ over the OLMo-7B base — i.e. claim 2 replicates on a new family + 7B student.

## Risks (ranked)
1. **vLLM olmo3 on H100** (smoke §2.2) — the Gemma-style stack risk. If it fails, no OPCD is possible.
2. **7B-student OPCD memory** (§2.5) — student is 4× the Qwen student; `--gpu-mem 0.22` is a guess, tune.
3. **32B OPCD** needs the served-teacher path (§3) — extra topology, do last.
4. System-prompt override (§ derisked, verify in §2.4).
