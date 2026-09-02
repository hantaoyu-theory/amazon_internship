#!/usr/bin/env python3
"""Independent-flag decomposition (as in the paper tables) PLUS a new forall-drop flag; Semantic is the
residual (wrong+parseable, none of XOR->OR / forall-drop / forall-scope / extra-prem). % of all N rollouts,
Vampire-scored. Other columns are UNCHANGED vs the prior 5-flag version; forall-drop is pulled out of Semantic.
  FOL_PROVER=./bin/vampire python3 err_pw2.py '<json {cell:path}>' --test <test.json> --workers 48
"""
import json, sys, os, re
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "core"))
from verify import extract_fol
from fol_to_tptp import verdict_e
from err_table import prec_flags, marks
def _n(s): return re.sub(r"[^a-z0-9]", "", s.lower())
def _vc(args):
    i, row, gp, gc = args
    g = str(row.get("gold_answer")); prem, concl = extract_fol(row.get("full_text",""))
    if concl is None: return ("unparseable",)
    try: v,_ = verdict_e(prem, concl, timeout=3); vp = str(v)
    except Exception: vp = "ERR"
    if vp == g: return ("correct",)
    sm = marks(prem, concl); gm = marks(gp, gc or "")
    f_xor = gm["xor"] > sm["xor"]
    f_fadrop = sm["fa"] < gm["fa"]
    fp,_ = prec_flags(prem, concl); f_fascope = fp and sm["fa"] > 0
    f_extra = bool(concl) and bool(_n(concl)) and any(_n(p)==_n(concl) for p in prem)
    return ("wrong", f_xor, f_fadrop, f_fascope, f_extra)
if __name__ == "__main__":
    a = sys.argv[1:]; test = a[a.index("--test")+1] if "--test" in a else "data/proverqa_test.json"
    W = int(a[a.index("--workers")+1]) if "--workers" in a else 48
    cells = json.loads(a[0]); T = json.load(open(test))
    cols = ["acc","unpars","XOR","fadrop","fascope","extra","sem"]
    print(f"{'cell':<18}" + "".join(f"{h:>8}" for h in cols))
    for name, path in cells.items():
        if not os.path.exists(path): print(f"{name:<18} MISSING"); continue
        recs = [json.loads(l) for l in open(path)]; S = len(recs)//len(T)
        args = [(i, r, T[i//S]["gold_fol_premises"], T[i//S].get("gold_fol_conclusion","")) for i,r in enumerate(recs)]
        with ProcessPoolExecutor(max_workers=W) as ex: res = list(ex.map(_vc, args, chunksize=8))
        N = len(recs); n_ok = sum(1 for r in res if r[0]=="correct")
        unp = sum(1 for r in res if r[0]=="unparseable")
        X=FD=FS=E=SEM=0
        for r in res:
            if r[0] != "wrong": continue
            _, fx, ffd, ffs, fe = r
            if fx: X+=1               # independent flags (unchanged vs prior table)
            if ffs: FS+=1
            if fe: E+=1
            if not (fx or ffs or fe):        # the OLD 'semantic' residual, now split:
                if ffd: FD+=1                #   forall-drop  (dropped a universal)
                else:   SEM+=1               #   true semantic residual
        v = [100*n_ok/N, 100*unp/N, 100*X/N, 100*FD/N, 100*FS/N, 100*E/N, 100*SEM/N]
        print(f"{name:<18}" + "".join(f"{x:>8.1f}" for x in v))
