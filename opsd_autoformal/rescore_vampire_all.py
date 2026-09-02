"""Parallel Vampire cross-validation of all key reported cells. For each cell: recompute the Vampire
verdict on the frozen model FOL, compare to the stored z3 pred + gold. Report z3-acc vs Vampire-acc,
agreement, and how many z3-Unknowns Vampire resolves. Multiprocessing over CPU cores."""
import json,glob,os,sys,re
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,"core")
from verify import extract_fol
from fol_to_tptp import verdict_e

def one(row):
    g=str(row.get("gold_answer")); zp=str(row.get("pred"))
    prem,concl=extract_fol(row.get("full_text",""))
    if concl is None: vp="None"
    else:
        try: v,_=verdict_e(prem,concl,timeout=3); vp=str(v)
        except Exception: vp="None"
    return (zp,vp,g)

def score_cell(fn):
    rows=[json.loads(l) for l in open(fn) if l.strip()]
    n=len(rows)
    with ProcessPoolExecutor(max_workers=180) as ex:
        res=list(ex.map(one, rows, chunksize=4))
    z3c=sum(zp==g for zp,vp,g in res); vc=sum(vp==g for zp,vp,g in res)
    agree=sum(zp==vp for zp,vp,g in res)
    z3unk=sum(zp not in ("True","False") for zp,vp,g in res)
    fixed=sum((zp not in ("True","False")) and vp==g for zp,vp,g in res)
    return dict(n=n, z3=round(100*z3c/n,1), vamp=round(100*vc/n,1),
                agree=round(100*agree/n,1), z3unk=z3unk, fixed=fixed)

if __name__=="__main__":
    import json as J
    files=J.load(open(sys.argv[1]))   # {tag: path}
    out={}
    for tag,fn in files.items():
        d=score_cell(fn); out[tag]=d
        print(f"{tag:26s} z3={d['z3']:5} vamp={d['vamp']:5} agree={d['agree']:5}% z3unk={d['z3unk']:3} vfixed={d['fixed']}", flush=True)
    J.dump(out, open("results/vampire_crosscheck.json","w"), indent=1)
    print("DONE")
