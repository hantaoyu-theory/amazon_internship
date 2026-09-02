import json, os, sys, collections
from math import comb
from concurrent.futures import ProcessPoolExecutor
os.environ["TOKENIZERS_PARALLELISM"]="false"
sys.path.insert(0,"core"); sys.path.insert(0,".")
from verify import extract_fol
from fol_to_tptp import verdict_e

def row(r):
    g=str(r.get("gold_answer")); p,c=extract_fol(r.get("full_text","") or "")
    try: v,_=verdict_e(p,c,timeout=3); v=str(v)
    except Exception: v="None"
    cwa=v if v in ("True","False") else "False"   # CWA: not-provable -> False (ProntoQA is closed-world)
    return 1 if cwa==g else 0
def p4(cs):
    t=0.0;n=0
    for i in range(0,len(cs),8): cc=sum(cs[i:i+8]); t+=comb(cc,4)/comb(8,4); n+=1
    return round(100*t/n,1)

ROLL="/opt/dlami/nvme/reeval16k/roll"
m=json.load(open("results/reeval_manifest.json"))
freq=collections.Counter(x["cell"] for x in m)   # cell names appearing >1x are collided (in+ood)
def fpath(x):
    # collided cell -> kind-qualified filename (reeval_collided16k.sh); unique cell -> plain name
    key = f'{x["kind"]}_{x["cell"]}' if freq[x["cell"]]>1 else x["cell"]
    return os.path.join(ROLL, f"eval_reeval16k_{key}.jsonl")

out={}; missing=[]
with ProcessPoolExecutor(max_workers=96) as ex:
    for x in m:
        f=fpath(x)
        if not os.path.exists(f):
            missing.append(f'{x["kind"]}|{x["cell"]}'); continue
        rows=[json.loads(l) for l in open(f)]
        cs=list(ex.map(row, rows, chunksize=8))
        key=f'{x["target"]}|{x["kind"]}|{x["T"]}|{x["priv"]}|{x["M"]}'   # unambiguous, table-ready
        out[key]={"cwa_pass4":p4(cs),"cwa_acc":round(100*sum(cs)/len(cs),1),"n":len(rows),
                  "target":x["target"],"kind":x["kind"],"T":x["T"],"priv":x["priv"],"M":x["M"],"cell":x["cell"]}
        print(f"[cwa] {key}: p4={out[key]['cwa_pass4']} acc={out[key]['cwa_acc']} n={out[key]['n']}", flush=True)

json.dump(out, open("results/reeval16k_pronto_scores.json","w"), indent=1)
print(f"[cwa] wrote results/reeval16k_pronto_scores.json ({len(out)}/52 cells); missing {len(missing)}: {missing}")
