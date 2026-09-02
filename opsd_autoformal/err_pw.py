#!/usr/bin/env python3
"""Independent-flag error decomposition matching the ProverQA table columns:
   unparseable | XOR->OR | forall-scope | extra-prem | semantic   (as % of ALL N rollouts).
Vampire-scored (verdict_e) so Acc + the wrong-SET match reported Vampire accuracy. Dataset-agnostic:
join rollouts positionally to a --test set (rec[k*S..k*S+S-1] == test[k]). Flags overlap (a rollout
can trip several), semantic = wrong+parseable with NONE of {XOR->OR, forall-scope, extra-prem}.

  FOL_PROVER=./bin/vampire python3 err_pw.py '<json {cell:path}>' --test data/proofwriter_gold_test.json --workers 32
"""
import json, sys, os, re
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "core"))
from verify import extract_fol
from fol_to_tptp import verdict_e
from err_table import prec_flags, marks

def _n(s): return re.sub(r"[^a-z0-9]", "", s.lower())

def _vamp(row):
    g = str(row.get("gold_answer")); prem, concl = extract_fol(row.get("full_text", ""))
    if concl is None: return 0
    try:
        v, _ = verdict_e(prem, concl, timeout=3); return int(str(v) == g)
    except Exception:
        return 0

CATS = ["unparseable", "XOR->OR", "forall-scope", "extra-prem", "semantic"]

def decomp(path, T, workers):
    recs = [json.loads(l) for l in open(path)]
    n = len(T); assert len(recs) % n == 0, f"{path}: {len(recs)} not divisible by {n}"
    S = len(recs) // n
    gm = [marks(r["gold_fol_premises"], r.get("gold_fol_conclusion", "") or "") for r in T]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        vc = list(ex.map(_vamp, recs, chunksize=8))
    C = {c: 0 for c in CATS}; n_ok = 0
    for i, r in enumerate(recs):
        if vc[i]:
            n_ok += 1; continue
        prem, concl = extract_fol(r["full_text"])
        if prem is None:
            C["unparseable"] += 1; continue
        sm = marks(prem, concl); g = gm[i // S]
        f_xor = g["xor"] > sm["xor"]
        fp, _ = prec_flags(prem, concl); f_fa = fp and sm["fa"] > 0
        f_extra = bool(concl) and bool(_n(concl)) and any(_n(p) == _n(concl) for p in prem)
        if f_xor:   C["XOR->OR"] += 1
        if f_fa:    C["forall-scope"] += 1
        if f_extra: C["extra-prem"] += 1
        if not (f_xor or f_fa or f_extra): C["semantic"] += 1
    N = len(recs)
    return dict(N=N, acc=100 * n_ok / N, C={c: 100 * C[c] / N for c in CATS})

if __name__ == "__main__":
    args = sys.argv[1:]
    test = "data/proverqa_test.json"; workers = 32
    if "--test" in args: test = args[args.index("--test") + 1]
    if "--workers" in args: workers = int(args[args.index("--workers") + 1])
    cells = json.loads(args[0])
    T = json.load(open(test))
    rows = [(name, decomp(p, T, workers)) for name, p in cells.items() if os.path.exists(p)]
    w = max((len(n) for n, _ in rows), default=12) + 1
    hdr = f"{'cell':<{w}}{'Acc':>7}" + "".join(f"{c:>14}" for c in CATS)
    print(hdr); print("-" * len(hdr))
    for name, d in rows:
        print(f"{name:<{w}}{d['acc']:>6.1f}%" + "".join(f"{d['C'][c]:>13.1f}%" for c in CATS))
    json.dump({n: d for n, d in rows}, open("/tmp/errpw_results.json", "w"), indent=1)
