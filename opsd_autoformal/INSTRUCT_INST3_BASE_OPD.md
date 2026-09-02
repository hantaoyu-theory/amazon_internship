# inst3: OPD column for the 4B-student BASE-author table (4 cells) — LOCAL-then-ingest

## What this is
Fill the "Model as scorer (OPD)" column for the **4B-student, BASE-author** table — 4 cells, authors {4b,8b,14b,32b}.
OPD = the 4B student rolls out ON-POLICY (live, BARE, NL-only); a frozen xB teacher conditioned on the SAME
privilege as the author (here BASE — the teacher sees BARE NL only, NO gold, `--hint opd`) scores the rollouts (β=0 forward-KL).
This is the on-policy sibling of the base soft-KL cells you already ran.

## Your 4 cells
`run_opd_priv.sh 4b <A> base` for A ∈ {4b, 8b, 14b, 32b}. Teacher = frozen xB BASE, bare NL (--hint opd), NO gold.

## Step 0 — pull code (10 files; run_opd_priv.sh is NEW, gen.py updated with the 'answer' hint)
```bash
cd ~/hantaoyu/opsd_autoformal
B=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal
for f in run_opd_priv.sh opsd_train.py opsd_core/opsd_trainer.py opsd_core/proverqa_collator.py \
         gen.py eval.py train_common.py prompts_opsd_style.py accelerate.yaml accelerate_single.yaml; do
  aws s3 cp $B/$f $f --region eu-south-1
done
chmod +x run_opd_priv.sh
```

## Step 1 — run the 4 cells (each = 8-GPU colocate on-policy train + 8192 greedy eval; 32b uses device_map teacher)
```bash
cd ~/hantaoyu/opsd_autoformal
bash run_opd_priv.sh 4b 4b base 2>&1 | tee logs/opd_base_4b_a4b.log
bash run_opd_priv.sh 4b 8b base 2>&1 | tee logs/opd_base_4b_a8b.log
bash run_opd_priv.sh 4b 14b base 2>&1 | tee logs/opd_base_4b_a14b.log
bash run_opd_priv.sh 4b 32b base 2>&1 | tee logs/opd_base_4b_a32b.log   # LAST — 32b teacher via device_map, slow
```
Tags: `opd_base_4bstu_teacher<A>`. SANITY: train log says `teacher=frozen <A> + base (--hint opd, no gold)`;
loss should be a stable ~0.2, `on_policy_loss` present (student is rolling out). The 32b cell auto-switches
to TEACHER_DEVICE_MAP=auto + accelerate_single (1 process) — expect ~80s/step, run it last.

## Step 2 — report per-step z3 (LOCAL)
```bash
for A in 4b 8b 14b 32b; do tag=opd_base_4bstu_teacher${A}
  echo "== $tag =="; for f in $(ls results/ab_opsd/eval_${tag}_s*.jsonl 2>/dev/null|sort -t s -k2 -n); do
    st=$(echo $f|grep -oE '_s[0-9]+'|grep -oE '[0-9]+')
    python3 -c "import json;r=[json.loads(l) for l in open('$f')];print('  s$st',round(100*sum(1 for x in r if x.get('answer_correct'))/len(r),1))"
  done; done
```

## Step 3 — ingest into the VOCAB sub-tree's opd column, seed1
```bash
B=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_proverqa_newprompt/checkpoint
ORD=1
for A in 4b 8b 14b 32b; do
  tag=opd_base_4bstu_teacher${A}; dst="$B/qwen3_4b_seeing_${A}_base_opd/soft/seed${ORD}"
  [ "$(aws s3 ls "$dst/" --recursive --region eu-south-1 2>/dev/null|grep -c adapter_model)" -gt 0 ] && { echo "SKIP $dst populated"; continue; }
  python3 - "$tag" "$ORD" > /tmp/es.json <<'PY'
import json,glob,re,sys
tag,ordn=sys.argv[1],int(sys.argv[2]); acc={}
for f in glob.glob(f"results/ab_opsd/eval_{tag}_s*.jsonl"):
    st=int(re.search(r'_s(\d+)',f).group(1)); r=[json.loads(l) for l in open(f)]
    if len(r)>=300: acc[st]=round(100*sum(1 for x in r if x.get("answer_correct"))/len(r),1)
pk=max(acc.items(),key=lambda kv:kv[1])
print(json.dumps({"acc_per_step":{str(k):acc[k] for k in sorted(acc)},"peak":pk[1],"peak_step":pk[0],
  "objective":"opd_on_policy","author_mode":"base","teacher":"frozen_<A>_base_opd","seed":ordn,"temperature":0,"n_test":300},indent=1))
PY
  aws s3 cp /tmp/es.json "$dst/eval_scores.json" --region eu-south-1 --only-show-errors
  aws s3 cp /opt/dlami/nvme/ckpt_ladder/ckpt_${tag}/ "$dst/" --recursive --region eu-south-1 \
    --exclude "*" --include "checkpoint-*/adapter_model.safetensors" --include "checkpoint-*/adapter_config.json" --only-show-errors
  echo "$dst: $(aws s3 ls $dst/ --recursive --region eu-south-1|grep -c adapter_model) adapters"
done
```

## Failure modes
1. Stale opsd_train/opsd_trainer → re-pull Step 0. 32b needs the device_map path in opsd_trainer.py.
2. Verify teacher log says `--hint opd` (bare NL, NOT tier-3/gold, NOT vocab). If gold or vocab, wrong hint.
3. 32b LAST (device_map, slow). Don't force 8-proc for 32b.
4. Write to `_base_opd` folders only.
