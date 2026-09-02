#!/bin/bash
# INST2: OOD eval on ProofWriter AND FOLIO for every trained cell in the 5 (student x privilege) tables.
# For each SFT / DPS(ladder) / OPD cell: pull the PEAK in-domain checkpoint (peak_step from eval_scores.json),
# eval it on each OOD set (greedy, temp 0), z3-score answer_correct. Skip cells with no adapter (not run yet).
#
# OOD sets:  proofwriter (data/proofwriter_gold_test.json, 300)  and  folio (data/folio_test.json, 203)
# Tables:    (1.7b,gold) (1.7b,base) (4b,gold) (4b,vocab) (4b,base)
# Columns:   sft, ladder(=DPS), opd. Authors: 1.7b 4b 8b 14b 32b (skips any absent box).
#
#   Usage: ./run_ood_eval.sh                    # all 5 tables, BOTH ood sets
#          ./run_ood_eval.sh 4b vocab           # one table, both ood sets
set -u
cd "$(dirname "$0")"
export BARE_STMT=1 PATH=/home/ubuntu/hantaoyu/.venv/bin:$PATH HF_HOME=/opt/dlami/nvme/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export NCCL_SOCKET_IFNAME=enp71s0 VLLM_DISABLE_CUSTOM_ALL_REDUCE=1 VLLM_ALLREDUCE_USE_SYMM_MEM=0
PY=/home/ubuntu/hantaoyu/.venv/bin/python3
region=eu-south-1; REG=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_proverqa_newprompt
RC=$REG/checkpoint; DATA=s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/data
LOCAL=/opt/dlami/nvme/ckpt_ladder; OUT=results/ood_eval; mkdir -p "$OUT" logs
ts(){ date +%H:%M:%S; }
mdl(){ case "$1" in 1.7b) echo Qwen/Qwen3-1.7B;; 4b) echo Qwen/Qwen3-4B;; 8b) echo Qwen/Qwen3-8B;;
                   14b) echo Qwen/Qwen3-14B;; 32b) echo Qwen/Qwen3-32B;; *) echo BAD;; esac; }

# OOD sets: name -> data file
declare -A OODF=( [proofwriter]=data/proofwriter_gold_test.json [folio]=data/folio_test.json )
declare -A OODS3=( [proofwriter]=proofwriter_gold_test.json [folio]=folio_test.json )
for name in "${!OODF[@]}"; do
  f=${OODF[$name]}; [ -s "$f" ] || aws s3 cp "$DATA/${OODS3[$name]}" "$f" --region $region --only-show-errors
  [ -s "$f" ] || { echo "FATAL: no $f"; exit 1; }
  echo "[ood] $name = $($PY -c "import json;print(len(json.load(open('$f'))))") items ($f)"
done

# which tables
if [ $# -eq 2 ]; then TABLES="$1:$2"; else
  TABLES="1.7b:gold 1.7b:base 4b:gold 4b:vocab 4b:base"; fi

peak_step(){ aws s3 cp "$RC/$1/soft/seed1/eval_scores.json" - --region $region 2>/dev/null \
    | $PY -c 'import json,sys;d=json.load(sys.stdin);print(d.get("peak_step") or "")' 2>/dev/null; }
pull_peak(){ local box=$1 step=$2; local dst=$LOCAL/ood_${box}_s${step}; mkdir -p "$dst"
  [ -f "$dst/adapter_model.safetensors" ] && { echo "$dst"; return 0; }
  aws s3 cp "$RC/$box/soft/seed1/checkpoints/checkpoint-${step}/" "$dst/" --recursive --region $region --only-show-errors 2>/dev/null
  [ -f "$dst/adapter_model.safetensors" ] || aws s3 cp "$RC/$box/soft/seed1/checkpoint-${step}/" "$dst/" --recursive --region $region --only-show-errors 2>/dev/null
  [ -f "$dst/adapter_model.safetensors" ] && echo "$dst" || echo ""
}

# ---- Phase 1: pull peak adapters + build the eval job list (one job per cell x ood set) ----
JOBS=()   # each entry: "tag|model|adapter|oodfile"
for pair in $TABLES; do stu=${pair%%:*}; priv=${pair##*:}; MS=$(mdl "$stu")
  for A in 1.7b 4b 8b 14b 32b; do for col in sft ladder opd; do
    box=qwen3_${stu}_seeing_${A}_${priv}_${col}
    step=$(peak_step "$box"); [ -z "$step" ] && { echo "[$box] no peak_step (absent/not run) -> SKIP"; continue; }
    ad=$(pull_peak "$box" "$step"); [ -z "$ad" ] && { echo "[$box] adapter s$step not on S3 -> SKIP"; continue; }
    for oname in proofwriter folio; do
      tag=ood_${oname}_${stu}_${priv}_${col}_${A}
      [ -s "$OUT/eval_${tag}.jsonl" ] && { echo "[$tag] done, skip"; continue; }
      JOBS+=("$tag|$MS|$ad|${OODF[$oname]}")
    done
    echo "[$box] queued peak s$step (proofwriter+folio)"
  done; done
done
echo "[ood] ${#JOBS[@]} eval jobs queued $(ts)"

# ---- Phase 2: eval 8-way in parallel (each job = 1 GPU) ----
i=0
for job in "${JOBS[@]}"; do
  IFS='|' read -r tag model adapter oodf <<< "$job"
  CUDA_VISIBLE_DEVICES=$((i%8)) $PY eval.py --model "$model" --adapter "$adapter" \
    --data "$oodf" --tag "$tag" --tp 1 --temperature 0 --max-new 8192 --gpu-mem 0.9 > logs/${tag}.log 2>&1 &
  i=$((i+1)); [ $((i%8)) -eq 0 ] && wait
done; wait
mv results/eval_ood_*.jsonl "$OUT/" 2>/dev/null

# ---- Phase 3: aggregate -> per-(oodset,table) json + upload ----
$PY - "$OUT" "$TABLES" "${OODF[proofwriter]}" "${OODF[folio]}" > $OUT/ood_eval_all.json <<'PYEOF'
import json,os,sys
OUTD,TABLES,PWF,FOF=sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4]
oodsets={"proofwriter":PWF,"folio":FOF}
meta={}
for name,f in oodsets.items():
    d=json.load(open(f)); meta[name]=(len(d),{x["id"] for x in d if x["gold_answer"]!="Unknown"})
def score(oname,tag):
    f=f"{OUTD}/eval_{tag}.jsonl"
    if not os.path.exists(f): return None
    N,comm=meta[oname]
    r=[json.loads(l) for l in open(f) if l.strip()]
    if len(r)<max(1,N-40): return None
    cm=[x for x in r if x.get("id") in comm]
    return {"overall":round(100*sum(1 for x in r if x.get("answer_correct"))/len(r),1),
            "committal":round(100*sum(1 for x in cm if x.get("answer_correct"))/len(cm),1) if cm else None,"n":len(r)}
out={}
for oname in ("proofwriter","folio"):
    out[oname]={}
    for pair in TABLES.split():
        stu,priv=pair.split(":"); out[oname][pair]={}
        for A in ("1.7b","4b","8b","14b","32b"):
            row={c:score(oname,f"ood_{oname}_{stu}_{priv}_{c}_{A}") for c in ("sft","ladder","opd")}
            if any(row.values()): out[oname][pair][A]=row
print(json.dumps({"metric":"OOD (greedy temp0, peak in-domain ckpt), z3 answer_correct; each cell={overall,committal,n}",
 "ood_sets":{k:{"n":meta[k][0],"n_committal":len(meta[k][1])} for k in meta},
 "note":"each cell = OOD acc of the checkpoint with highest in-domain ProverQA eval score",
 "results":out},indent=1))
PYEOF
echo "=== OOD results (proofwriter + folio) ==="; cat $OUT/ood_eval_all.json
aws s3 cp $OUT/ood_eval_all.json "$REG/ood_eval_all.json" --region $region --only-show-errors

# ---- per-box ood_scores.json (both sets in one file) + raw rollouts ----
for pair in $TABLES; do stu=${pair%%:*}; priv=${pair##*:}
  for A in 1.7b 4b 8b 14b 32b; do for col in sft ladder opd; do
    box=qwen3_${stu}_seeing_${A}_${priv}_${col}
    pw=$OUT/eval_ood_proofwriter_${stu}_${priv}_${col}_${A}.jsonl
    fo=$OUT/eval_ood_folio_${stu}_${priv}_${col}_${A}.jsonl
    [ -s "$pw" ] || [ -s "$fo" ] || continue
    [ -s "$pw" ] && aws s3 cp "$pw" "$RC/$box/soft/seed1/eval_rollouts/eval_ood_proofwriter.jsonl" --region $region --only-show-errors
    [ -s "$fo" ] && aws s3 cp "$fo" "$RC/$box/soft/seed1/eval_rollouts/eval_ood_folio.jsonl" --region $region --only-show-errors
    $PY - "$pw" "$fo" "${OODF[proofwriter]}" "${OODF[folio]}" > /tmp/oods.json <<'PY2'
import json,os,sys
pw,fo,pwf,fof=sys.argv[1:5]
def sc(evf,dataf):
    if not os.path.exists(evf): return None
    d=json.load(open(dataf)); comm={x["id"] for x in d if x["gold_answer"]!="Unknown"}
    r=[json.loads(l) for l in open(evf) if l.strip()]; cm=[x for x in r if x.get("id") in comm]
    return {"overall":round(100*sum(1 for x in r if x.get("answer_correct"))/len(r),1),
            "committal":round(100*sum(1 for x in cm if x.get("answer_correct"))/len(cm),1) if cm else None,"n":len(r)}
print(json.dumps({"proofwriter":sc(pw,pwf),"folio":sc(fo,fof)}))
PY2
    aws s3 cp /tmp/oods.json "$RC/$box/soft/seed1/ood_scores.json" --region $region --only-show-errors
  done; done
done
echo "OOD_EVAL_DONE $(ts)"
