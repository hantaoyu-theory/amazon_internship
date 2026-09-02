# inst2 + inst3: BARE-prompt student cells (1.7b) — LOCAL-ONLY

**Goal:** fill the 1.7b BARE-prompt STUDENT cells so we can measure the distillation gap = how close the
trained student (no hint at eval) gets to its base+hint CEILING. Ceilings (already measured on inst1, BARE,
matched 36864): **gold 90.7, skeleton 73.0, vocab 60.0, base(no-hint) 48.7.**

inst1 is running **gold sSFT** itself. You two take skeleton + vocab, both objectives.

## Division
- **inst2:** `sft 1.7b skeleton`, then `opsd 1.7b skeleton`
- **inst3:** `sft 1.7b vocab`, then `opsd 1.7b vocab`
(If one instance is faster, it can also pick up `opsd 1.7b gold` — ping inst1 first to avoid dup.)

## Step 0 — pull updated code (6 files; BARE_STMT gate lives in train_common.py + gen.py)
```bash
cd ~/hantaoyu/opsd_autoformal
B=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal
for f in run_bare_ab.sh gen.py train_common.py opsd_train.py opsd_core/proverqa_collator.py eval.py; do
  aws s3 cp $B/$f $f --region eu-south-1
done
```
`opsd_train.py` MUST be pulled (holds the `--hint` argparse choices incl. skeleton/vocab). `run_bare_ab.sh`
sets `BARE_STMT=1` internally (the BARE prompt: original SYSTEM guardrail + bare-statement question).

## Step 1 — run (LOCAL-ONLY; regenerates a fresh BARE trace, trains, evals 8 ckpts @36864)
inst2:
```bash
bash run_bare_ab.sh sft  1.7b skeleton 2>&1 | tee logs/abbare_sft_skeleton_17b.log
bash run_bare_ab.sh opsd 1.7b skeleton 2>&1 | tee logs/abbare_opsd_skeleton_17b.log
```
inst3:
```bash
bash run_bare_ab.sh sft  1.7b vocab 2>&1 | tee logs/abbare_sft_vocab_17b.log
bash run_bare_ab.sh opsd 1.7b vocab 2>&1 | tee logs/abbare_opsd_vocab_17b.log
```

## Step 2 — report per-step z3 (do NOT upload; local only)
```bash
for tag in abbare_sft_skeleton_17b abbare_opsd_skeleton_17b; do   # inst3: swap skeleton->vocab
  echo "== $tag =="
  for f in results/ab_opsd/eval_${tag}_s*.jsonl; do
    st=$(echo $f|grep -oE '_s[0-9]+'|grep -oE '[0-9]+')
    python3 -c "import json;r=[json.loads(l) for l in open('$f')];print('  s$st',round(100*sum(1 for x in r if x.get('answer_correct'))/len(r),1))"
  done | sort -t s -k2 -n
done
```
Send agent1 the peaks. We pair each student peak with its ceiling to get the distillation gap.

## Guardrails
- LOCAL-ONLY: everything under `results/ab_opsd/` tagged `abbare_`. NO S3, NO registry ingest.
- Eval is at `--max-new 8192` (UNIFIED train/gen/eval budget). Do not change it. (Superseded the old 36864 ceiling-matched budget: never mix budgets across gen and eval.)
- If gen/train dies: send agent1 the tail of `logs/abbare_<obj>_<priv>_17b_{gen,train}.log`.
