# inst2: 4B-student ladder — +3 author = 32B — LOCAL-ONLY

**Goal:** fill the **4B-student** table's +3 (32B author) row — 2 entries. Student = 4B throughout.
We already have (inst1): 4B<-8B ladder 85.7 / author 84.7 / golddirect 85.7; inst3 does the 14B row.
Question: does a 32B author help the 4B student, or (like the 1.7B table, where 32B author DROPPED to
~71) does too-strong an author hurt?

Two cells (gold content constant; the only variable is how the 32B trace is used):
- **author32b** = 4B hard-SFTs the 32B's OWN gold-privileged tokens (copy the stronger model)
- **ladder**    = 4B re-derives its OWN trace seeing the 32B+gold reasoning as reference (privilege)

## Step 0 — pull code (7 files; ladder hint + --shard + tp-aware runner)
```bash
cd ~/hantaoyu/opsd_autoformal
B=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal
for f in gen.py sft_train.py train_common.py eval.py opsd_train.py opsd_core/proverqa_collator.py run_ladder_4bstudent.sh; do
  aws s3 cp $B/$f $f --region eu-south-1
done
```

## Step 1 — run (self-contained). NOTE: 32B author gen uses tensor-parallel tp=2 (4 shards of 2 GPUs).
```bash
cd ~/hantaoyu/opsd_autoformal
bash run_ladder_4bstudent.sh 32b 2>&1 | tee logs/4bstu_32b_run.log
```
This: gen 32B+gold author trace (tp=2, 4 shards) → gen 4B ladder trace (tp=1, 8 shards) →
hard-SFT `hardsft_4bstu_ladder32b` + `hardsft_4bstu_author32b` (student=4B, 450 steps, ckpts s50..s450 on
NVMe) → eval each on the 300-test @8192. All BARE_STMT=1 / all-1200.

## Step 2 — report (LOCAL only, no S3)
The runner prints per-step z3 for both cells at the end. Also send the 2 trace accs (32B author, 4B ladder).
```bash
for tag in hardsft_4bstu_ladder32b hardsft_4bstu_author32b; do
  echo "== $tag =="; for f in results/ab_opsd/eval_${tag}_s*.jsonl; do
    st=$(echo $f|grep -oE '_s[0-9]+'|grep -oE '[0-9]+')
    python3 -c "import json;r=[json.loads(l) for l in open('$f')];print('  s$st',round(100*sum(1 for x in r if x.get('answer_correct'))/len(r),1))"
  done | sort -t s -k2 -n
done
```
Send agent1: ladder32b peak, author32b peak, 32B-trace acc, 4B-ladder-trace acc.

## Guardrails
- LOCAL-ONLY, results/ab_opsd/, tags `*4bstu*32b*`. NO S3, NO registry ingest. ckpts go to /opt/dlami/nvme (in runner).
- **32B gen = tp=2** (already set). If a gen shard OOMs at 8192, tell agent1 (drop gpu-mem to 0.8 or tp=4).
- Watch disk: ckpts are on NVMe (28TB) — good — but if `df -h /` on root climbs toward full, ping agent1.
- If a shard/train dies: send agent1 the tail of the relevant logs/ file.
