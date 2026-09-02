#!/usr/bin/env python3
"""Exact-Zhao-literal pass^4: per problem, 1 iff all 4 of a single 4-seed draw (the first 4 of the 8)
are Vampire-correct, averaged over problems. Also prints acc (mean over 8) and the C(c,4)/C(8,4)
estimator over all 8 for comparison.
  FOL_PROVER=./bin/vampire python3 pass4_literal.py <cells.json> --workers 80
"""
import json, sys, os
from concurrent.futures import ProcessPoolExecutor
from math import comb
sys.path.insert(0, "core")
from verify import extract_fol
from fol_to_tptp import verdict_e
def one(row):
    g = str(row.get("gold_answer")); prem, concl = extract_fol(row.get("full_text", ""))
    if concl is None: return 0
    try: v,_ = verdict_e(prem, concl, timeout=3); return int(str(v) == g)
    except Exception: return 0
if __name__ == "__main__":
    a = sys.argv[1:]; W = int(a[a.index("--workers")+1]) if "--workers" in a else 80
    cells = json.load(open(a[0])); S = 8
    print(f"{'cell':<20}{'acc':>7}{'p4_literal':>12}{'p4_Cest':>10}")
    out = {}
    for tag, fn in cells.items():
        rows = [json.loads(l) for l in open(fn) if l.strip()]
        if len(rows) % S: print(f"{tag}: not /8 ({len(rows)})"); continue
        with ProcessPoolExecutor(max_workers=W) as ex: vc = list(ex.map(one, rows, chunksize=4))
        n = len(rows)//S
        acc = 100*sum(vc)/len(rows)
        lit = 100*sum(1 if all(vc[i*S:i*S+4]) else 0 for i in range(n))/n   # first-4 all correct
        cest = 100*sum(comb(sum(vc[i*S:(i+1)*S]), 4)/comb(S, 4) for i in range(n))/n
        out[tag] = {"acc": round(acc,1), "p4_literal": round(lit,1), "p4_Cest": round(cest,1)}
        print(f"{tag:<20}{acc:>6.1f}%{lit:>11.1f}{cest:>10.1f}", flush=True)
    json.dump(out, open("results/pass4_literal.json", "w"), indent=1)
