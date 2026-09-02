# inst2: OPSD column (model-as-scorer) — 4 cells — LOCAL-ONLY

Fill the "Model as scorer (OPD)" column for these 4 cells. OPSD = student rolls out ON-POLICY (live,
NL-only, BARE prompt); a frozen TEACHER + GOLD scores the rollouts (tier-3 forward-KL). T==S = self-teacher;
T>S = cross-model frozen teacher (verified working: inst1 smoke-tested 1.7b-student/4b-teacher, loss stable).

Your 4 cells:
- Model(1.7B) table: teacher=4B  -> `run_opsd_ladder.sh 1.7b 4b`
- Model(1.7B) table: teacher=8B  -> `run_opsd_ladder.sh 1.7b 8b`
- Model(4B)  table: teacher=4B  -> `run_opsd_ladder.sh 4b 4b`   (self-teacher)
- Model(4B)  table: teacher=8B  -> `run_opsd_ladder.sh 4b 8b`

## Step 0 — pull code (7 files; opsd_trainer.py NOW has teacher_model_path — the earlier skew is fixed)
```bash
cd ~/hantaoyu/opsd_autoformal
B=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal
for f in run_opsd_ladder.sh opsd_train.py opsd_core/opsd_trainer.py opsd_core/proverqa_collator.py gen.py eval.py train_common.py; do
  aws s3 cp $B/$f $f --region eu-south-1
done
```

## Step 1 — run the 4 cells (sequential; each is 8-GPU colocate train + 8192 eval)
```bash
cd ~/hantaoyu/opsd_autoformal
bash run_opsd_ladder.sh 1.7b 4b 2>&1 | tee logs/opsd_1.7b_t4b.log
bash run_opsd_ladder.sh 1.7b 8b 2>&1 | tee logs/opsd_1.7b_t8b.log
bash run_opsd_ladder.sh 4b  4b 2>&1 | tee logs/opsd_4b_t4b.log
bash run_opsd_ladder.sh 4b  8b 2>&1 | tee logs/opsd_4b_t8b.log
```
Each: on-policy OPSD, tier-3 gold teacher, 400 steps / save-50 / 8 ckpts, colocate vLLM gpu-mem 0.5,
eval @8192. Cross-model cells load a frozen teacher (4B/8B) alongside the student — fits 80GB for these
student sizes. Tags: `opsd_<S>stu_gold_teacher<T>`.

## Step 2 — report per-step z3 (LOCAL only, no S3)
The runner prints per-step at the end of each. Also:
```bash
for tag in opsd_1.7bstu_gold_teacher4b opsd_1.7bstu_gold_teacher8b opsd_4bstu_gold_teacher4b opsd_4bstu_gold_teacher8b; do
  echo "== $tag =="; for f in results/ab_opsd/eval_${tag}_s*.jsonl; do
    st=$(echo $f|grep -oE '_s[0-9]+'|grep -oE '[0-9]+')
    python3 -c "import json;r=[json.loads(l) for l in open('$f')];print('  s$st',round(100*sum(1 for x in r if x.get('answer_correct'))/len(r),1))"
  done | sort -t s -k2 -n
done
```
Send agent1 the 4 peaks.

## Guardrails
- LOCAL-ONLY, results/ab_opsd/, tags `opsd_*`. NO S3, NO registry ingest. ckpts -> /opt/dlami/nvme (in runner).
- If a cross-model cell OOMs (student+colocate+frozen-teacher), tell agent1 — drop --gpu-mem to 0.4.
- If OPSD launch errors with a teacher_model_path TypeError, you pulled a stale opsd_trainer.py — re-pull it.
