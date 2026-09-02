# inst3: OPSD column (model-as-scorer) — 4 cells — LOCAL-ONLY

Fill the "Model as scorer (OPD)" column for these 4 cells (the 14B & 32B teacher rows). OPSD = student
rolls out ON-POLICY (live, NL-only, BARE); a frozen TEACHER + GOLD scores the rollouts (tier-3 forward-KL).
All 4 are CROSS-MODEL (teacher > student) — uses --teacher-model-path (verified: inst1 smoke-tested the
frozen-teacher path, loss stable). 14B/32B teachers are LARGE — watch memory.

Your 4 cells:
- Model(1.7B) table: teacher=14B -> `run_opsd_ladder.sh 1.7b 14b`
- Model(1.7B) table: teacher=32B -> `run_opsd_ladder.sh 1.7b 32b`
- Model(4B)  table: teacher=14B -> `run_opsd_ladder.sh 4b 14b`
- Model(4B)  table: teacher=32B -> `run_opsd_ladder.sh 4b 32b`

## Step 0 — pull code (7 files; opsd_trainer.py NOW has teacher_model_path — earlier skew fixed)
```bash
cd ~/hantaoyu/opsd_autoformal
B=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal
for f in run_opsd_ladder.sh opsd_train.py opsd_core/opsd_trainer.py opsd_core/proverqa_collator.py gen.py eval.py train_common.py; do
  aws s3 cp $B/$f $f --region eu-south-1
done
```

## Step 1 — run the 4 cells (sequential). START WITH 14B (smaller teacher) to shake out any OOM first.
```bash
cd ~/hantaoyu/opsd_autoformal
bash run_opsd_ladder.sh 1.7b 14b 2>&1 | tee logs/opsd_1.7b_t14b.log
bash run_opsd_ladder.sh 4b  14b 2>&1 | tee logs/opsd_4b_t14b.log
bash run_opsd_ladder.sh 1.7b 32b 2>&1 | tee logs/opsd_1.7b_t32b.log
bash run_opsd_ladder.sh 4b  32b 2>&1 | tee logs/opsd_4b_t32b.log
```
**MEMORY WARNING:** the frozen teacher loads on EACH GPU alongside the student + colocate vLLM engine.
- 14B teacher (~28GB) + small student: should fit 80GB at gpu-mem 0.5, but if it OOMs, tell agent1.
- **32B teacher (~64GB bf16) will NOT fit** as a single-GPU frozen model beside the student+engine. The runner
  loads the teacher with plain from_pretrained (single-device). For 32B teacher, PING AGENT1 BEFORE RUNNING —
  it likely needs a sharded/device_map teacher (agent1's code change), not just a flag. Do the 14B cells first
  and report; hold the 32B cells until agent1 confirms the 32B-teacher path.

## Step 2 — report per-step z3 (LOCAL only)
```bash
for tag in opsd_1.7bstu_gold_teacher14b opsd_4bstu_gold_teacher14b opsd_1.7bstu_gold_teacher32b opsd_4bstu_gold_teacher32b; do
  echo "== $tag =="; for f in results/ab_opsd/eval_${tag}_s*.jsonl; do
    st=$(echo $f|grep -oE '_s[0-9]+'|grep -oE '[0-9]+')
    python3 -c "import json;r=[json.loads(l) for l in open('$f')];print('  s$st',round(100*sum(1 for x in r if x.get('answer_correct'))/len(r),1))"
  done | sort -t s -k2 -n
done
```
Send agent1 the peaks (14B cells first; 32B after agent1 confirms).

## Guardrails
- LOCAL-ONLY, results/ab_opsd/, tags `opsd_*`. NO S3, NO registry ingest. ckpts -> /opt/dlami/nvme.
- 32B teacher: HOLD + ping agent1 (single-device frozen 32B won't fit beside student+engine).
