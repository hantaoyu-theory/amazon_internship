#!/bin/bash
# GENERALIZED counterfactual-faithfulness eval for ANY (student, privilege) table.
# Produces the same 5-column CF table as cf763_1.7b_table.json / cf763_4b_table.json, for the
# base-teacher and vocab-teacher tables that don't have CF yet.
#
#   Usage:  ./run_cf_table.sh <student> <priv> [authors]
#     student : 1.7b | 4b        (the DISTILLED model whose adapters we eval)
#     priv    : gold | vocab | base   (what the teacher/author was shown; picks the box sub-tree & C1 gen mode)
#     authors : space list, default "4b 8b 14b 32b"   (the teacher/author sizes = the table ROWS)
#
#   Example (the 3 missing tables):
#     ./run_cf_table.sh 1.7b base      # Table 2
#     ./run_cf_table.sh 4b   vocab     # Table 4
#     ./run_cf_table.sh 4b   base      # Table 5
#
# 5 columns, all scored answer_correct vs CF gold_answer (z3 canonical), overall + committal(260):
#   C1 model-quality   = author-A + <priv> PRIVILEGE, gen on CF          (teacher's own faithfulness)
#   C2 base-after-see  = <student> BASE, LADDER (sees A's C1 trace), gen  (untrained student re-derivation)
#   C3 sft    soft-KL  = <student> soft-KL DIRECT adapter (peak), bare eval
#   C4 ladder soft-KL  = <student> soft-KL LADDER(=DPS) adapter (peak), bare eval
#   C5 opd    on-policy= <student> OPD adapter (peak), bare eval
# RESUMABLE: skips any C1/C2 trace or adapter eval already on disk. Aggregates -> table json + per-box cf_scores.
set -u
cd "$(dirname "$0")"
S="${1:?usage: <student 1.7b|4b> <priv gold|vocab|base> [authors]}"
PRIV="${2:?need priv gold|vocab|base}"
AUTHORS="${3:-1.7b 4b 8b 14b 32b}"   # include the self-author (1.7b) row by default
case "$PRIV" in gold|vocab|base) ;; *) echo "priv must be gold|vocab|base"; exit 1;; esac

export BARE_STMT=1 PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NCCL_SOCKET_IFNAME=enp71s0 VLLM_DISABLE_CUSTOM_ALL_REDUCE=1 VLLM_ALLREDUCE_USE_SYMM_MEM=0
PY=/home/ubuntu/hantaoyu/.venv/bin/python3
region=eu-south-1; REG=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_proverqa_newprompt
RC=$REG/checkpoint
CF=data/proverqa_cf_final.json
AB=results/ab_opsd; OUT=results/cf763_${S}_${PRIV}; mkdir -p "$AB" "$OUT" logs
ts(){ date +%H:%M:%S; }
mdl(){ case "$1" in 1.7b) echo Qwen/Qwen3-1.7B;; 4b) echo Qwen/Qwen3-4B;; 8b) echo Qwen/Qwen3-8B;;
                   14b) echo Qwen/Qwen3-14B;; 32b) echo Qwen/Qwen3-32B;; *) echo BAD;; esac; }
MS=$(mdl "$S"); [ "$MS" = BAD ] && { echo "bad student $S"; exit 1; }

# ensure CF data present
if [ ! -s "$CF" ]; then
  echo "[cf] pulling CF data from S3"
  aws s3 cp s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/data/proverqa_cf_final.json "$CF" --region $region --only-show-errors
fi
[ -s "$CF" ] || { echo "[cf] FATAL: no CF data at $CF"; exit 1; }
NCF=$($PY -c "import json;print(len(json.load(open('$CF'))))"); echo "[cf] $NCF CF items | student=$S priv=$PRIV authors='$AUTHORS' $(ts)"

# C1 gen mode by privilege
c1flag(){ case "$PRIV" in gold) echo "--privileged";; vocab) echo "--hint vocab";; base) echo "";; esac; }
C1FLAG=$(c1flag)

# ---------------- C1: author-A + priv gen on CF (author trace) ----------------
gen_c1(){ local A=$1; local M=$(mdl $A); local out=$AB/cf763_author_${A}_${PRIV}.jsonl
  [ -s "$out" ] && [ "$(wc -l <$out)" -ge $((NCF-20)) ] && { echo "[C1 $A] exists ($(wc -l <$out))"; return; }
  echo "[C1 $A/$PRIV] author gen on CF $(ts)"; local pids=()
  if [ "$A" = 32b ]; then
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 $PY gen.py --model "$M" --data "$CF" --n 100000 $C1FLAG \
      --max-new 8192 --temperature 0.7 --tp 8 --gpu-mem 0.9 --out $out > logs/cf_${S}_${PRIV}_c1_${A}.log 2>&1
  else
    for i in $(seq 0 7); do
      CUDA_VISIBLE_DEVICES=$i $PY gen.py --model "$M" --data "$CF" --n 100000 $C1FLAG --shard $i/8 \
        --max-new 8192 --temperature 0.7 --tp 1 --gpu-mem 0.85 --out ${out%.jsonl}.sh$i.jsonl > logs/cf_${S}_${PRIV}_c1_${A}.sh$i.log 2>&1 & pids+=($!)
    done; for p in "${pids[@]}"; do wait $p; done; cat ${out%.jsonl}.sh*.jsonl > $out; rm -f ${out%.jsonl}.sh*.jsonl
  fi
  echo "[C1 $A] $(wc -l <$out) rows $(ts)"
}
# ---------------- C2: student BASE LADDER gen on CF (sees A's C1 trace) ----------------
gen_c2(){ local A=$1; local auth=$AB/cf763_author_${A}_${PRIV}.jsonl; local out=$AB/cf763_ladder${S}_${PRIV}_from${A}.jsonl
  [ -s "$out" ] && [ "$(wc -l <$out)" -ge $((NCF-20)) ] && { echo "[C2 $A] exists"; return; }
  [ -s "$auth" ] || { echo "[C2 $A] MISSING C1 author trace, skip"; return 1; }
  echo "[C2 $A] $S base ladder gen on CF (ref=author $A/$PRIV) $(ts)"; local pids=()
  for i in $(seq 0 7); do
    CUDA_VISIBLE_DEVICES=$i $PY gen.py --model "$MS" --data "$CF" --n 100000 --hint ladder --author-traj "$auth" \
      --shard $i/8 --max-new 8192 --temperature 0.7 --tp 1 --gpu-mem 0.85 --out ${out%.jsonl}.sh$i.jsonl > logs/cf_${S}_${PRIV}_c2_${A}.sh$i.log 2>&1 & pids+=($!)
  done; for p in "${pids[@]}"; do wait $p; done; cat ${out%.jsonl}.sh*.jsonl > $out; rm -f ${out%.jsonl}.sh*.jsonl
  echo "[C2 $A] $(wc -l <$out) rows $(ts)"
}

# ===== PHASE A: gens (C1 then C2), authors sequential (each 8-GPU) =====
for A in $AUTHORS; do gen_c1 $A; done
for A in $AUTHORS; do gen_c2 $A; done

# ===== PHASE B: pull peak adapters (dynamic step + path), then eval bare on CF, 8-way parallel =====
peak_step(){ aws s3 cp "$RC/$1/soft/seed1/eval_scores.json" - --region $region 2>/dev/null \
    | $PY -c 'import json,sys;d=json.load(sys.stdin);print(d.get("peak_step") or "")' 2>/dev/null; }
pull_adapter(){ local box=$1 step=$2 dst=$3; mkdir -p "$dst"
  [ -f "$dst/adapter_model.safetensors" ] && return 0
  # path form differs across boxes: try nested checkpoints/ first, then flat
  aws s3 cp "$RC/$box/soft/seed1/checkpoints/checkpoint-${step}/" "$dst/" --recursive --region $region --only-show-errors 2>/dev/null
  [ -f "$dst/adapter_model.safetensors" ] || aws s3 cp "$RC/$box/soft/seed1/checkpoint-${step}/" "$dst/" --recursive --region $region --only-show-errors 2>/dev/null
  [ -f "$dst/adapter_model.safetensors" ]
}
declare -A COLMAP=( [sft]=sft [ladder]=ladder [opd]=opd )
i=0
for A in $AUTHORS; do for col in sft ladder opd; do
  box=qwen3_${S}_seeing_${A}_${PRIV}_${col}
  tag=cf763_${S}_${PRIV}_${col}_${A}
  [ -s "$OUT/eval_${tag}.jsonl" ] && { echo "[$tag] eval exists, skip"; continue; }
  step=$(peak_step "$box"); [ -z "$step" ] && { echo "[$tag] no peak_step (box $box absent), skip"; continue; }
  ad=/opt/dlami/nvme/ckpt_ladder/cf_${box}_s${step}
  if ! pull_adapter "$box" "$step" "$ad"; then echo "[$tag] adapter s$step not on S3, skip"; continue; fi
  echo "[$tag] eval @s$step $(ts)"
  CUDA_VISIBLE_DEVICES=$((i%8)) $PY eval.py --model "$MS" --adapter "$ad" --data "$CF" --tag $tag \
    --tp 1 --temperature 0 --max-new 8192 --gpu-mem 0.9 > logs/${tag}.log 2>&1 &
  i=$((i+1)); [ $((i%8)) -eq 0 ] && wait
done; done; wait
mv results/eval_cf763_${S}_${PRIV}_*.jsonl "$OUT/" 2>/dev/null

# ===== PHASE C: aggregate 5 columns -> table json + per-box cf_scores.json, upload =====
$PY - "$S" "$PRIV" "$OUT" "$AB" "$CF" "$AUTHORS" > $OUT/cf763_${S}_${PRIV}_table.json <<'PYEOF'
import json,os,sys,glob
S,PRIV,OUTD,AB,CF,AUTHORS=sys.argv[1:7]
authors=AUTHORS.split()
cf=json.load(open(CF)); N=len(cf)
# COMMITTAL = per-ROW gold_answer != "Unknown". NOT an id-set: `id` is NOT unique in the CF file
# (763 rows / 734 unique ids), and 9 ids carry BOTH a committal and an Unknown row -- an id-set
# filter therefore selects 270 rows instead of 260, silently inflating the denominator by 3.8%.
N_COMM=sum(1 for x in cf if x["gold_answer"]!="Unknown")
assert N_COMM==260, f"expected 260 committal CF rows, got {N_COMM} -- wrong CF instrument?"
def score(path):
    if not path or not os.path.exists(path): return None
    rows=[json.loads(l) for l in open(path) if l.strip()]
    if len(rows)<max(1,N-40): return None   # incomplete
    ov=round(100*sum(1 for x in rows if x.get("answer_correct"))/len(rows),1)
    cm=[x for x in rows if x.get("gold_answer")!="Unknown"]      # per-row, see N_COMM note
    cmv=round(100*sum(1 for x in cm if x.get("answer_correct"))/len(cm),1) if cm else None
    return {"overall":ov,"committal":cmv,"n":len(rows)}
tbl={}
for A in authors:
    c1=score(f"{AB}/cf763_author_{A}_{PRIV}.jsonl")
    c2=score(f"{AB}/cf763_ladder{S}_{PRIV}_from{A}.jsonl")
    c3=score(f"{OUTD}/eval_cf763_{S}_{PRIV}_sft_{A}.jsonl")
    c4=score(f"{OUTD}/eval_cf763_{S}_{PRIV}_ladder_{A}.jsonl")
    c5=score(f"{OUTD}/eval_cf763_{S}_{PRIV}_opd_{A}.jsonl")
    tbl[A]={"C1_model_quality":c1,"C2_base_after_seeing":c2,"C3_sft_soft":c3,"C4_ladder_soft":c4,"C5_opsd_soft":c5}
print(json.dumps({
 "metric":"CF-763 faithfulness (verdict-changing counterfactuals, 763 items, committal=260 True/False)",
 "student":S,"author_privilege":PRIV,
 "columns":"C1 model-Q / C2 base-after-seeing / C3 direct-soft-KL / C4 ladder(DPS)-soft-KL / C5 OPD",
 "each_cell":"{overall, committal(n=260), n} or null if not run",
 "table":tbl},indent=1))
PYEOF
echo "=== CF TABLE $S/$PRIV ==="; cat $OUT/cf763_${S}_${PRIV}_table.json

# upload table artifact to registry root + per-box cf_scores.json (so future audits find CF per box)
aws s3 cp $OUT/cf763_${S}_${PRIV}_table.json "$REG/cf763_${S}_${PRIV}_table.json" --region $region --only-show-errors
for A in $AUTHORS; do for col in sft ladder opd; do
  f=$OUT/eval_cf763_${S}_${PRIV}_${col}_${A}.jsonl; [ -s "$f" ] || continue
  box=qwen3_${S}_seeing_${A}_${PRIV}_${col}
  aws s3 cp "$f" "$RC/$box/soft/seed1/eval_rollouts/eval_cf_${col}_${A}.jsonl" --region $region --only-show-errors
  $PY - "$f" "$CF" > /tmp/cfs.json <<'PY2'
import json,sys
f,cf=sys.argv[1],sys.argv[2]
r=[json.loads(l) for l in open(f) if l.strip()]
ov=round(100*sum(1 for x in r if x.get("answer_correct"))/len(r),1)
cm=[x for x in r if x.get("gold_answer")!="Unknown"]   # per-ROW; id is NOT unique in the CF set
print(json.dumps({"cf_overall":ov,"cf_committal":round(100*sum(1 for x in cm if x.get("answer_correct"))/len(cm),1) if cm else None,"n":len(r),"n_committal":len(cm)}))
PY2
  aws s3 cp /tmp/cfs.json "$RC/$box/soft/seed1/cf_scores.json" --region $region --only-show-errors
done; done
echo "CF_TABLE_${S}_${PRIV}_DONE $(ts)"
