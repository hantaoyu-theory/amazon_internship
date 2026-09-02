"""Re-score EXISTING model generations with Vampire (FOL prover) instead of z3. No retraining — the
model's FOL is frozen in full_text. Compares z3-acc vs Vampire-acc, and reports how many of z3's
Unknowns Vampire resolves to a correct verdict (the z3-incompleteness test)."""
import json,sys,glob,os
sys.path.insert(0,"core")
from verify import extract_fol, verdict_of      # z3
from fol_to_tptp import verdict_e                # vampire
def rescore(fn, timeout=5.0):
    rows=[json.loads(l) for l in open(fn) if l.strip()]
    n=len(rows); z3c=vc=0; z3_unk_fixed=0; z3_unk=0; disagree=0
    for r in rows:
        g=str(r.get("gold_answer"))
        # z3 (use stored pred = already z3)
        zp=str(r.get("pred"))
        z3c += (zp==g)
        # vampire on the same extracted FOL
        prem,concl=extract_fol(r.get("full_text",""))
        if concl is None:
            vp="None"
        else:
            try: v,_=verdict_e(prem,concl,timeout=timeout); vp=str(v)
            except Exception: vp="None"
        vc += (vp==g)
        if zp not in ("True","False"):     # z3 Unknown/None/Inconsistent
            z3_unk+=1
            if vp==g: z3_unk_fixed+=1
        if zp!=vp: disagree+=1
    return dict(n=n, z3=round(100*z3c/n,1), vampire=round(100*vc/n,1),
                z3_unknowns=z3_unk, vampire_fixed=z3_unk_fixed, disagree=disagree)
if __name__=="__main__":
    for fn in sys.argv[1:]:
        tag=os.path.basename(fn).replace("eval_","").replace(".jsonl","")
        d=rescore(fn)
        print(f"{tag:34s} z3={d['z3']:5} vampire={d['vampire']:5} | z3-Unk={d['z3_unknowns']} vampire-fixed={d['vampire_fixed']} disagree={d['disagree']}")
