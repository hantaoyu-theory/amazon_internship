# inst3: ladder capacity-scaling — 14B author — LOCAL-ONLY

**Goal:** does a STRONGER author help the 1.7B student? We have the 4B-author result (inst1):
ladder 74.0 > author4b 67.0 ≈ gold-direct 65.7. You run the **14B-author** version (2 cells); inst2 runs 8B.
Question: does 14B-author ladder beat 4B-author ladder (74.0), or does the on-distribution penalty grow?

Both cells hold GOLD CONTENT constant; the only variable is the author size + whether the 1.7B re-derives
(ladder) vs copies the author's own tokens (author14b).

## Step 0 — pull updated code (7 files; adds ladder hint + --shard + the runner)
```bash
cd ~/hantaoyu/opsd_autoformal
B=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal
for f in gen.py sft_train.py train_common.py eval.py opsd_train.py opsd_core/proverqa_collator.py run_ladder_authorsize.sh; do
  aws s3 cp $B/$f $f --region eu-south-1
done
```

## Step 1 — run (self-contained: gens 14B author trace + 1.7B ladder trace, then hard-SFTs both cells)
```bash
cd ~/hantaoyu/opsd_autoformal
bash run_ladder_authorsize.sh 14b 2>&1 | tee logs/ladder_14b_run.log
```
This does, all BARE_STMT=1 / 8192 / all-1200 / 8-GPU sharded gen + 8-GPU train + 8192 eval:
1. `ladder_author_8b_gold` — 14B+gold author trace (1200 train)
2. `traj_bare_ladder14b_gold_17b` — 1.7B re-derives seeing the 14B reference
3. hard-SFT `hardsft_ladder14b_17b` (on trace #2) and `hardsft_author14b_17b` (on trace #1, the 14B's own tokens)
Each hard-SFT is epoch-based = 450 steps, ckpts s50..s450, evaled on the 300-test.

## Step 2 — report (do NOT upload; local only)
The runner prints per-step z3 at the end for both tags. Also:
```bash
for tag in hardsft_ladder14b_17b hardsft_author14b_17b; do
  echo "== $tag =="; for f in results/ab_opsd/eval_${tag}_s*.jsonl; do
    st=$(echo $f|grep -oE '_s[0-9]+'|grep -oE '[0-9]+')
    python3 -c "import json;r=[json.loads(l) for l in open('$f')];print('  s$st',round(100*sum(1 for x in r if x.get('answer_correct'))/len(r),1))"
  done | sort -t s -k2 -n
done
```
Also send the two TRACE accuracies (author trace + 1.7B ladder trace) the runner prints in Stage 1-2.
Send agent1: ladder14b peak, author14b peak, + the 2 trace accs.

## Guardrails
- LOCAL-ONLY, results/ab_opsd/, tags `*14b*`. NO S3, NO registry ingest.
- 14B (~28GB bf16) fits tp=1 on an 80GB H100 at gpu-mem 0.85. If a shard OOMs at 8192, tell agent1 — we can
  drop gpu-mem to 0.8 or, worst case, run 14B gen with --tp 2 (halve the shard count to 4). Train is LoRA so fine.
- If gen/train dies: send agent1 the tail of the relevant logs/ file.
