#!/usr/bin/env python3
"""Exclusive fine-grained categorization of EVERY rollout (priority order), + dump a diverse sample
(one per distinct problem) of the RESIDUAL so we can verify what genuine 'well-formed, right quantifiers,
wrong meaning' errors actually look like. Vampire-scored.
  FOL_PROVER=./bin/vampire python3 err_full.py <rollout.jsonl> --test <test.json> --dump 12 --workers 20
Priority: correct > unparseable > malformed(None) > XOR->OR > forall-drop > forall-scope > extra-prem > residual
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
    if prem is None or concl is None: return (i, "unparseable", "")
    try: v,_ = verdict_e(prem, concl, timeout=3); vp = str(v)
    except Exception: vp = "ERR"
    if vp == g: return (i, "correct", vp)
    if vp in ("None","ERR"): return (i, "malformed", vp)   # solver couldn't parse -> unreliable structure
    sm = marks(prem, concl); gm = marks(gp, gc or "")
    if gm["xor"] > sm["xor"]: return (i, "XOR->OR", vp)
    if sm["fa"] < gm["fa"]:   return (i, "forall-drop", vp)
    fp,_ = prec_flags(prem, concl)
    if fp and sm["fa"] > 0:   return (i, "forall-scope", vp)
    if bool(concl) and bool(_n(concl)) and any(_n(p)==_n(concl) for p in prem): return (i, "extra-prem", vp)
    return (i, "residual", vp)
ORDER = ["correct","unparseable","malformed","XOR->OR","forall-drop","forall-scope","extra-prem","residual"]
if __name__ == "__main__":
    a = sys.argv[1:]; test = a[a.index("--test")+1] if "--test" in a else "data/proverqa_test.json"
    W = int(a[a.index("--workers")+1]) if "--workers" in a else 20
    D = int(a[a.index("--dump")+1]) if "--dump" in a else 12
    path = a[0]; T = json.load(open(test)); recs = [json.loads(l) for l in open(path)]
    S = len(recs)//len(T)
    args = [(i, r, T[i//S]["gold_fol_premises"], T[i//S].get("gold_fol_conclusion","")) for i,r in enumerate(recs)]
    with ProcessPoolExecutor(max_workers=W) as ex: res = list(ex.map(_cat, args, chunksize=8))
    N = len(recs); c = Counter(b for _,b,_ in res)
    print(f"N={N}  " + "  ".join(f"{k}={c.get(k,0)}({100*c.get(k,0)/N:.1f}%)" for k in ORDER))
    # dump residual, one per distinct problem for diversity
    seen=set(); dump=[]
    for i,b,vp in res:
        if b=="residual" and (i//S) not in seen:
            seen.add(i//S); dump.append((i,vp))
        if len(dump)>=D: break
    print(f"\nRESIDUAL: {c.get('residual',0)} rollouts across {len({(i//S) for i,b,_ in res if b=='residual'})} distinct problems; showing {len(dump)}\n"+"="*90)
    for k,(i,vp) in enumerate(dump):
        r=recs[i]; t=T[i//S]; prem,concl=extract_fol(r["full_text"])
        print(f"\n### residual {k+1} [prob {i//S} smp {i%S}] gold={r.get('gold_answer')} vampire={vp} | Q: {t['q']}")
        print("  GOLD:", " | ".join(t["gold_fol_premises"]) + "  ⊢ " + str(t.get("gold_fol_conclusion","")))
        print("  STU :", " | ".join(prem or []) + "  ⊢ " + str(concl))
