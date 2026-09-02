#!/usr/bin/env python3
"""Exclusive per-cell categorization for a GRID of cells (counts only), Vampire-scored.
Priority: correct > unparseable > malformed(None) > XOR->OR > forall-drop > forall-scope > extra-prem > residual.
  FOL_PROVER=./bin/vampire python3 err_grid.py '<json {cell:path}>' --test <test.json> --workers 48
"""
import json, sys, os, re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "core"))
from verify import extract_fol
from fol_to_tptp import verdict_e
from err_table import prec_flags, marks
def _n(s): return re.sub(r"[^a-z0-9]", "", s.lower())
def _cat(args):
    i, row, gp, gc = args
    g = str(row.get("gold_answer")); prem, concl = extract_fol(row.get("full_text",""))
    if prem is None or concl is None: return "unparseable"
    try: v,_ = verdict_e(prem, concl, timeout=3); vp = str(v)
    except Exception: vp = "ERR"
    if vp == g: return "correct"
    if vp in ("None","ERR"): return "malformed"
    sm = marks(prem, concl); gm = marks(gp, gc or "")
    if gm["xor"] > sm["xor"]: return "xor"
    if sm["fa"] < gm["fa"]: return "fadrop"
    fp,_ = prec_flags(prem, concl)
    if fp and sm["fa"] > 0: return "fascope"
    if bool(concl) and bool(_n(concl)) and any(_n(p)==_n(concl) for p in prem): return "extra"
    return "residual"
if __name__ == "__main__":
    a = sys.argv[1:]; test = a[a.index("--test")+1] if "--test" in a else "data/proverqa_test.json"
    W = int(a[a.index("--workers")+1]) if "--workers" in a else 48
    cells = json.loads(a[0]); T = json.load(open(test))
    hdr = ["acc","unpars","malf","xor","fadrop","fascope","extra","resid"]
    print(f"{'cell':<20}" + "".join(f"{h:>8}" for h in hdr))
    for name, path in cells.items():
        if not os.path.exists(path): print(f"{name:<20} MISSING {path}"); continue
        recs = [json.loads(l) for l in open(path)]; S = len(recs)//len(T)
        args = [(i, r, T[i//S]["gold_fol_premises"], T[i//S].get("gold_fol_conclusion","")) for i,r in enumerate(recs)]
        with ProcessPoolExecutor(max_workers=W) as ex: res = list(ex.map(_cat, args, chunksize=8))
        N = len(recs); c = Counter(res)
        vals = [c.get("correct",0), c.get("unparseable",0)+c.get("malformed",0), c.get("malformed",0),
                c.get("xor",0), c.get("fadrop",0), c.get("fascope",0), c.get("extra",0), c.get("residual",0)]
        # print unpars as (unparseable+malformed) folded, malf separately for reference
        print(f"{name:<20}" + "".join(f"{100*v/N:>8.1f}" for v in vals))
