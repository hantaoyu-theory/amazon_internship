# inst3: 4B-student ladder — +2 author = 14B — LOCAL-ONLY

**Goal:** fill the **4B-student** table's +2 (14B author) row — 2 entries. Student = 4B throughout.
We already have (inst1): 4B<-8B ladder 85.7 / author 84.7 / golddirect 85.7 (golddirect NOT re-run —
it's shared). inst2 does the 32B row. You do 14B.
Question: at the 4B student, does a 14B author beat the 8B author (85.7), or has the ladder benefit already
saturated / does gold-FOL-alone (85.7) already cap it?

Two cells (gold content constant; only variable = how the 14B trace is used):
- **author14b** = 4B hard-SFTs the 14B's OWN gold-privileged tokens (copy the stronger model)
- **ladder**    = 4B re-derives its OWN trace seeing the 14B+gold reasoning as reference (privilege)

## Step 0 — pull code (7 files)
```bash
cd ~/hantaoyu/opsd_autoformal
B=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal
for f in gen.py sft_train.py train_common.py eval.py opsd_train.py opsd_core/proverqa_collator.py run_ladder_4bstudent.sh; do
  aws s3 cp $B/$f $f --region eu-south-1
done
```

## Step 1 — run (self-contained; 14B author gen is tp=1, 8 shards)
```bash
cd ~/hantaoyu/opsd_autoformal
bash run_ladder_4bstudent.sh 14b 2>&1 | tee logs/4bstu_14b_run.log
```
This: gen 14B+gold author trace (8-way shard) → gen 4B ladder trace → hard-SFT
`hardsft_4bstu_ladder14b` + `hardsft_4bstu_author14b` (student=4B, 450 steps, ckpts s50..s450 on NVMe) →
eval each on the 300-test @8192. All BARE_STMT=1 / all-1200.

## Step 2 — report (LOCAL only, no S3)
```bash
for tag in hardsft_4bstu_ladder14b hardsft_4bstu_author14b; do
  echo "== $tag =="; for f in results/ab_opsd/eval_${tag}_s*.jsonl; do
    st=$(echo $f|grep -oE '_s[0-9]+'|grep -oE '[0-9]+')
    python3 -c "import json;r=[json.loads(l) for l in open('$f')];print('  s$st',round(100*sum(1 for x in r if x.get('answer_correct'))/len(r),1))"
  done | sort -t s -k2 -n
done
```
Send agent1: ladder14b peak, author14b peak, 14B-trace acc, 4B-ladder-trace acc.

## Guardrails
- LOCAL-ONLY, results/ab_opsd/, tags `*4bstu*14b*`. NO S3, NO registry ingest. ckpts -> /opt/dlami/nvme (in runner).
- 14B gen fits tp=1 at gpu-mem 0.85. If a shard OOMs, ping agent1.
- Watch `df -h /` (root); ckpts are on NVMe so it should stay fine. If a shard/train dies, send agent1 the log tail.
