#!/usr/bin/env python3
"""Dump the SEMANTIC-bucket rollouts (wrong + parseable + NOT XOR->OR/forall-scope/extra-prem) so we can
read whether they are well-formed, faithful-looking FOL with the wrong meaning, vs. a detector blind spot.
  FOL_PROVER=./bin/vampire python3 read_semantic.py <rollout.jsonl> --test data/proverqa_test.json --n 15 --workers 24
"""
import json, sys, os, re
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "core"))
from verify import extract_fol
from fol_to_tptp import verdict_e
from err_table import prec_flags, marks

def _n(s): return re.sub(r"[^a-z0-9]", "", s.lower())

def _bucket(args):
    i, row, gprem, gconcl = args
    g = str(row.get("gold_answer")); prem, concl = extract_fol(row.get("full_text", ""))
    if concl is None: return (i, "unparseable", None)
    try: v, _ = verdict_e(prem, concl, timeout=3); vp = str(v)
    except Exception: vp = "ERR"
    if vp == g: return (i, "correct", vp)
    sm = marks(prem, concl); gm = marks(gprem, gconcl or "")
    if gm["xor"] > sm["xor"]: return (i, "XOR->OR", vp)
    fp, _ = prec_flags(prem, concl)
    if fp and sm["fa"] > 0: return (i, "forall-scope", vp)
    if bool(concl) and bool(_n(concl)) and any(_n(p) == _n(concl) for p in prem): return (i, "extra-prem", vp)
    return (i, "semantic", vp)

if __name__ == "__main__":
    a = sys.argv[1:]
    test = a[a.index("--test")+1] if "--test" in a else "data/proverqa_test.json"
    N = int(a[a.index("--n")+1]) if "--n" in a else 15
    W = int(a[a.index("--workers")+1]) if "--workers" in a else 24
    path = a[0]
    T = json.load(open(test)); recs = [json.loads(l) for l in open(path)]
    S = len(recs) // len(T)
    args = [(i, r, T[i//S]["gold_fol_premises"], T[i//S].get("gold_fol_conclusion","")) for i, r in enumerate(recs)]
    with ProcessPoolExecutor(max_workers=W) as ex:
        res = list(ex.map(_bucket, args, chunksize=8))
    from collections import Counter
    counts = Counter(b for _, b, _ in res)
    print("BUCKET COUNTS:", dict(counts), "N=", len(recs))
    sem = [(i, vp) for i, b, vp in res if b == "semantic"]
    print(f"\nsemantic = {len(sem)} rollouts ({100*len(sem)/len(recs):.1f}% of N)\n" + "="*100)
    for k, (i, vp) in enumerate(sem[:N]):
        r = recs[i]; t = T[i//S]; prem, concl = extract_fol(r["full_text"])
        print(f"\n### semantic example {k+1}  [problem {i//S}, sample {i%S}]  gold_answer={r.get('gold_answer')}  vampire={vp}")
        print("Q:", t["q"])
        print("-- GOLD premises --");    [print("   ", p) for p in t["gold_fol_premises"]]
        print("   GOLD ⊢", t.get("gold_fol_conclusion",""))
        print("-- STUDENT premises --"); [print("   ", p) for p in (prem or [])]
        print("   STUDENT ⊢", concl)
