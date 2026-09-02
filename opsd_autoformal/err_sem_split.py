#!/usr/bin/env python3
"""Split the SEMANTIC bucket: how much is solver-MALFORMED (Vampire verdict None/ERR -> the FOL passed
our lenient regex but the solver can't parse it: spaces in terms, hyphens, NL) vs. PARSEABLE-BUT-WRONG
(a real True/False/Unknown/Inconsistent that just disagrees with gold)."""
import json, sys, os, re
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "core"))
from verify import extract_fol
from fol_to_tptp import verdict_e
from err_table import prec_flags, marks
def _n(s): return re.sub(r"[^a-z0-9]", "", s.lower())
def _b(args):
    i, row, gp, gc = args
    g = str(row.get("gold_answer")); prem, concl = extract_fol(row.get("full_text",""))
    if concl is None: return ("unparseable", "")
    try: v,_ = verdict_e(prem, concl, timeout=3); vp = str(v)
    except Exception: vp = "ERR"
    if vp == g: return ("correct", vp)
    sm = marks(prem, concl); gm = marks(gp, gc or "")
    if gm["xor"] > sm["xor"]: return ("XOR->OR", vp)
    fp,_ = prec_flags(prem, concl)
    if fp and sm["fa"] > 0: return ("forall-scope", vp)
    if bool(concl) and bool(_n(concl)) and any(_n(p)==_n(concl) for p in prem): return ("extra-prem", vp)
    return ("semantic", vp)
if __name__ == "__main__":
    a = sys.argv[1:]; test = a[a.index("--test")+1] if "--test" in a else "data/proverqa_test.json"
    W = int(a[a.index("--workers")+1]) if "--workers" in a else 24
    cells = json.loads(a[0]); T = json.load(open(test))
    print(f"{'cell':<26}{'acc':>6}{'sem%':>7}{'  sem=malformed(None)':>22}{'  sem=parseable-wrong':>22}")
    for name, path in cells.items():
        if not os.path.exists(path): print(f"{name}: MISSING"); continue
        recs = [json.loads(l) for l in open(path)]; S = len(recs)//len(T)
        args = [(i, r, T[i//S]["gold_fol_premises"], T[i//S].get("gold_fol_conclusion","")) for i,r in enumerate(recs)]
        with ProcessPoolExecutor(max_workers=W) as ex: res = list(ex.map(_b, args, chunksize=8))
        N = len(recs); n_ok = sum(1 for b,_ in res if b=="correct")
        sem = [vp for b,vp in res if b=="semantic"]
        malformed = sum(1 for vp in sem if vp in ("None","ERR"))
        pw = len(sem) - malformed
        print(f"{name:<26}{100*n_ok/N:>5.1f}%{100*len(sem)/N:>6.1f}%"
              f"{100*malformed/N:>18.1f}%{100*pw/N:>21.1f}%")
