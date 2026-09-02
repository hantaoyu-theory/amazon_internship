#!/usr/bin/env python3
"""ProofWriter in-domain error decomposition, doc's 7-column layout.
Independent (overlapping) counts on WRONG rollouts. XOR→OR / XOR-par are 0 (PW is ⊕-free).
unparsable is exact; coref-split / for-all-* use MY detector (section2_analysis) — absolute
scale differs from the doc's (unrecoverable) detector, but within-PW comparisons are valid."""
import json, sys, os, glob
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "core"))
from section2_analysis import split_groups, marks
from verify import extract_fol

T = json.load(open("data/proofwriter_gold_test.json"))
ROLL = sys.argv[1] if len(sys.argv) > 1 else "results/section2/pwroll"

def decomp(path):
    recs = [json.loads(l) for l in open(path)]
    S = max(1, len(recs) // len(T))
    d = dict(N=len(recs), nok=0, nw=0, unp=0, cor=0, x2o=0, fap=0, xpar=0, fam=0)
    for i, r in enumerate(recs):
        if r["answer_correct"]:
            d["nok"] += 1; continue
        d["nw"] += 1
        g = T[i // S]; gx, gf = marks(g["gold_fol_premises"], g.get("gold_fol_conclusion", "") or "")
        ps, cs = extract_fol(r["full_text"])
        if ps is None:
            d["unp"] += 1; continue
        sx, sf = marks(ps, cs)
        if split_groups(ps, cs): d["cor"] += 1        # coref-split (my edit-1 detector)
        if gx > sx: d["x2o"] += 1                      # XOR→OR (0 on PW: gx==0)
        if gx > 0 and sx > gx: d["xpar"] += 1          # XOR-par (0 on PW)
        if gf > 0 and sf >= gf: d["fap"] += 1          # for-all-par: ∀ present but wrong
        if gf > 0 and sf < gf: d["fam"] += 1           # for-all-miss: dropped a ∀
    d["acc"] = 100 * d["nok"] / d["N"]
    return d

cells = {}
for f in glob.glob(f"{ROLL}/eval_iclr_pw_*.jsonl"):
    b = os.path.basename(f)[len("eval_iclr_pw_"):]
    b = b[:b.rfind("_s")]
    parts = b.split("_"); priv = parts[0]; teacher = parts[-1]; method = "_".join(parts[1:-1])
    cells[(teacher, priv, method)] = f

for t in ("1.7b", "4b"):
    for priv in ("base", "gold"):
        print(f"\n### {t} {priv.capitalize()}  — PW in-domain (⊕-free ⇒ XOR cols = 0)")
        print(f"{'':6}{'Acc':>6}{'#Wrong':>8}{'unpars':>8}{'coref':>7}{'XOR→OR':>8}{'∀-par':>7}{'XORpar':>8}{'∀-miss':>8}")
        for m, lbl in (("sft", "SFT"), ("ladder", "DPS"), ("opd", "OPD")):
            f = cells.get((t, priv, m))
            if not f:
                print(f"{lbl:6}  (missing)"); continue
            d = decomp(f)
            print(f"{lbl:6}{d['acc']:>6.1f}{d['nw']:>8}{d['unp']:>8}{d['cor']:>7}{d['x2o']:>8}{d['fap']:>7}{d['xpar']:>8}{d['fam']:>8}")
