#!/usr/bin/env python3
"""Error decomposition as % of ALL rollouts: each cell value = (# WRONG rollouts that trip error E) / N,
where N = total rollouts (2400 = 300 x 8). 5 formatting errors (Semantic dropped). Corrected canonical
parser. Reuses marks (error_decomp) + prec_flags (err_table).
  FOL_PROVER=./bin/vampire python3 err6_all.py '<json {cell:path}>' --test <test.json> --workers 96
"""
import json, sys, os, re, itertools
from difflib import SequenceMatcher
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "core"))
from verify import extract_fol
from fol_to_tptp import verdict_e
from error_decomp import marks
from err_table import prec_flags
PRED = re.compile(r'\b([A-Za-z][A-Za-z0-9_]{2,})\s*\(')
PREF = re.compile(r'^(has|have|is|are|was|were|can|do|does|possess|possesses|being|be|the)_')
def _norm(p):
    n = PREF.sub('', p.lower()); return re.sub(r'(s|es|ed|ing|er|ers|ly)$', '', n)
def coref_split(fols):
    names = sorted({m.lower() for f in fols for m in PRED.findall(f or "")})
    for a, b in itertools.combinations(names, 2):
        na, nb = _norm(a), _norm(b)
        if na and (na == nb or SequenceMatcher(None, na, nb).ratio() >= 0.85): return True
    return False
def one(args):
    i, row, gp, gc = args
    g = str(row.get("gold_answer")); prem, concl = extract_fol(row.get("full_text", ""))
    if concl is None: return ("unpars",)
    try: v, _ = verdict_e(prem, concl, timeout=3); vp = str(v)
    except Exception: vp = "None"
    if vp == g: return ("correct",)
    if vp in ("None", "ERR"): return ("unpars",)
    sm = marks(prem, concl); gm = marks(gp, gc or "")
    xor = gm["xor"] > sm["xor"]; fad = sm["fa"] < gm["fa"]
    fas = prec_flags(prem, concl)[0] and sm["fa"] > 0
    cor = coref_split((prem or []) + [concl])
    return ("wrong", xor, fad, fas, cor)
if __name__ == "__main__":
    a = sys.argv[1:]
    test = a[a.index("--test")+1] if "--test" in a else "data/proverqa_test.json"
    W = int(a[a.index("--workers")+1]) if "--workers" in a else 96
    cells = json.loads(a[0]); T = json.load(open(test))
    cols = ["acc", "Unpars", "XOR", "fa-drop", "fa-scope", "Coref", "(N)"]
    print(f"{'cell':<20}" + "".join(f"{h:>9}" for h in cols), flush=True)
    for name, path in cells.items():
        if not os.path.exists(path): print(f"{name:<20} MISSING"); continue
        recs = [json.loads(l) for l in open(path)]; S = len(recs)//len(T)
        args = [(i, r, T[i//S]["gold_fol_premises"], T[i//S].get("gold_fol_conclusion", "")) for i, r in enumerate(recs)]
        with ProcessPoolExecutor(max_workers=W) as ex: res = list(ex.map(one, args, chunksize=8))
        N = len(recs); nok = sum(1 for r in res if r[0] == "correct")
        unp = sum(1 for r in res if r[0] == "unpars")
        pw = [r for r in res if r[0] == "wrong"]
        X = sum(1 for r in pw if r[1]); FD = sum(1 for r in pw if r[2]); FS = sum(1 for r in pw if r[3]); C = sum(1 for r in pw if r[4])
        p = lambda x: 100*x/N
        vals = [100*nok/N, p(unp), p(X), p(FD), p(FS), p(C)]
        print(f"{name:<20}" + "".join(f"{x:>9.1f}" for x in vals) + f"{N:>9}", flush=True)
    print("DONE", flush=True)
