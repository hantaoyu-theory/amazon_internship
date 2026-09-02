#!/usr/bin/env python3
"""Decompose the SEMANTIC bucket further: how much is really forall-DROP (student has fewer universals
than gold -> rules written without an explicit forall, so they never instantiate) vs solver-malformed
vs a true residual."""
import json, sys, os, re
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "core"))
from verify import extract_fol
from fol_to_tptp import verdict_e
from err_table import prec_flags, marks
def _n(s): return re.sub(r"[^a-z0-9]", "", s.lower())
def _b(args):
    i, row, gp, gc = args
    g = str(row.get("gold_answer")); prem, concl = extract_fol(row.get("full_text",""))
    if concl is None: return ("unparseable", 0, 0)
    try: v,_ = verdict_e(prem, concl, timeout=3); vp = str(v)
    except Exception: vp = "ERR"
    if vp == g: return ("correct", 0, 0)
    sm = marks(prem, concl); gm = marks(gp, gc or "")
    if gm["xor"] > sm["xor"]: return ("XOR->OR", 0, 0)
    fp,_ = prec_flags(prem, concl)
    if fp and sm["fa"] > 0: return ("forall-scope", 0, 0)
    if bool(concl) and bool(_n(concl)) and any(_n(p)==_n(concl) for p in prem): return ("extra-prem", 0, 0)
    return ("semantic", 1 if sm["fa"] < gm["fa"] else 0, 1 if vp in ("None","ERR") else 0)
if __name__ == "__main__":
    a = sys.argv[1:]; test = a[a.index("--test")+1] if "--test" in a else "data/proverqa_test.json"
    W = int(a[a.index("--workers")+1]) if "--workers" in a else 20
    cells = json.loads(a[0]); T = json.load(open(test))
    print(f"{'cell':<24}{'sem%':>7}{'  ∀-drop':>10}{'  malformed':>12}{'  true-residual':>16}")
    for name, path in cells.items():
        if not os.path.exists(path): print(f"{name}: MISSING"); continue
        recs = [json.loads(l) for l in open(path)]; S = len(recs)//len(T)
        args = [(i, r, T[i//S]["gold_fol_premises"], T[i//S].get("gold_fol_conclusion","")) for i,r in enumerate(recs)]
        with ProcessPoolExecutor(max_workers=W) as ex: res = list(ex.map(_b, args, chunksize=8))
        N = len(recs); sem = [(fd, mf) for b, fd, mf in res if b == "semantic"]
        n = len(sem); fadrop = sum(fd for fd,_ in sem); malf = sum(mf for _,mf in sem)
        resid = n - fadrop - malf  # note: a malformed one could also be fa-drop; count fa-drop first
        # cleaner: categorize each into exactly one (malformed > fa-drop > residual)
        c_malf = sum(1 for fd,mf in sem if mf); c_fa = sum(1 for fd,mf in sem if not mf and fd); c_res = sum(1 for fd,mf in sem if not mf and not fd)
        print(f"{name:<24}{100*n/N:>6.1f}%{100*c_fa/N:>9.1f}%{100*c_malf/N:>11.1f}%{100*c_res/N:>15.1f}%")
