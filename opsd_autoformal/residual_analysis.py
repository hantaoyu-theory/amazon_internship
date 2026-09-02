#!/usr/bin/env python3
"""Find the UNEXPLAINED wrong rollouts: Vampire-wrong AND parseable AND hitting NONE of the current
buckets (coref, XOR->OR, fa_par, xor_par, fa_miss). Quantify the residual, measure how much candidate
NEW flags (neg / exists / implication-count / and / or count mismatch vs gold) would explain, and print
gold-FOL vs student-FOL for a sample so we can name the missing error types. Usage:
  FOL_PROVER=./bin/vampire python3 residual_analysis.py <cell_label> <rollout.jsonl> [nshow]"""
import json, sys, os
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "core"))
from verify import extract_fol
from fol_to_tptp import verdict_e
from err_table import prec_flags, marks, split_groups

T = json.load(open("data/proverqa_test.json"))
GM = [marks(r["gold_fol_premises"], r.get("gold_fol_conclusion", "") or "") for r in T]


def vamp(row):
    g = str(row.get("gold_answer")); prem, concl = extract_fol(row.get("full_text", ""))
    if concl is None:
        return (0, "NOFOL")
    try:
        v, _ = verdict_e(prem, concl, timeout=3); return (int(str(v) == g), str(v))
    except Exception:
        return (0, "ERR")


def analyze(label, path, nshow=10):
    recs = [json.loads(l) for l in open(path)]; S = len(recs) // len(T)
    with ProcessPoolExecutor(max_workers=160) as ex:
        res = list(ex.map(vamp, recs, chunksize=8))
    import re as _re

    def _stem(w):
        w = w.lower().replace("-", "").replace("_", "")
        for suf in ("ing", "es", "ed", "s"):
            if len(w) - len(suf) >= 4 and w.endswith(suf):
                return w[:-len(suf)]
        return w

    def morph_coref(prem, concl):
        """coref-split that survives STEMMING (host/hosts, possess/possesses) — beyond split_groups'
        case+underscore norm. Flags if >=2 raw predicate spellings stem to the same root."""
        t = "\n".join(prem) + ("\n" + concl if concl else "")
        raw = {w for w in _re.findall(r"[A-Za-z][A-Za-z0-9_\-]{3,}", t)}
        g = {}
        for w in raw:
            g.setdefault(_stem(w), set()).add(w)
        return any(len(v) > 1 for v in g.values())

    def _n(s):
        return _re.sub(r"[^a-z0-9]", "", s.lower())

    def assumed_concl(prem, concl):
        """student copied the CONCLUSION (or its stripped form) in as a PREMISE -> begs the question."""
        if not concl:
            return False
        c = _n(concl)
        return c != "" and any(_n(p) == c for p in prem)

    def bad_symbol(prem, concl):
        """a predicate token containing a hyphen (parses as a fol block but the solver mangles 'a-b')."""
        t = "\n".join(prem) + ("\n" + (concl or ""))
        return bool(_re.search(r"[A-Za-z0-9]\-[A-Za-z0-9]", t))

    n_resid = 0
    extra = dict(neg=0, exists=0, impl=0, conj=0, disj=0, iff=0, len_short=0, len_long=0,
                 morph_coref=0, assumed_concl=0, bad_symbol=0, solver_none=0, xor_added=0)
    residual = []
    for i, r in enumerate(recs):
        correct, vv = res[i]
        if correct:
            continue
        prem, concl = extract_fol(r["full_text"])
        if prem is None:
            continue                                   # unparseable = already a bucket
        sm = marks(prem, concl); g = GM[i // S]
        sg = bool(split_groups(prem, concl))
        fp, xp = prec_flags(prem, concl)
        flagged = (sg or g["xor"] > sm["xor"] or sm["fa"] < g["fa"]
                   or (fp and sm["fa"] > 0) or (xp and sm["xor"] >= g["xor"] and g["xor"] > 0))
        if flagged:
            continue                                   # explained by an existing bucket
        n_resid += 1
        gp = T[i // S]["gold_fol_premises"]; gc = T[i // S].get("gold_fol_conclusion") or ""
        st = "\n".join(prem) + "\n" + (concl or ""); gt = "\n".join(gp) + "\n" + gc
        if sm["neg"] != g["neg"]:      extra["neg"] += 1
        if sm["ex"] != g["ex"]:        extra["exists"] += 1
        if st.count("→") != gt.count("→"): extra["impl"] += 1
        if st.count("∧") != gt.count("∧"): extra["conj"] += 1
        if st.count("∨") != gt.count("∨"): extra["disj"] += 1
        if st.count("↔") != gt.count("↔"): extra["iff"] += 1
        if len(prem) < len(gp):        extra["len_short"] += 1   # fewer premise lines than gold
        if len(prem) > len(gp):        extra["len_long"] += 1    # more premise lines than gold
        if sm["xor"] > g["xor"]:       extra["xor_added"] += 1   # spurious ⊕ (OR->XOR), opposite of xor2or
        if morph_coref(prem, concl):   extra["morph_coref"] += 1 # coref-split under STEMMING (host/hosts)
        if assumed_concl(prem, concl): extra["assumed_concl"] += 1  # copied conclusion in as a premise
        if bad_symbol(prem, concl):    extra["bad_symbol"] += 1  # hyphen in a predicate -> solver mangles
        if vv in (None, "None", "ERR", "NOFOL"): extra["solver_none"] += 1  # fol block parses but no verdict
        residual.append((i // S, r.get("gold_answer"), vv, gp, gc, prem, concl))
    print(f"\n##### {label}: residual (wrong & parseable & NO existing flag) = {n_resid}/{len(recs)} = {100*n_resid/len(recs):.1f}% of all rollouts")
    print(f"   candidate NEW flags among the {n_resid} residual (count / % of residual):")
    for k, v in extra.items():
        print(f"     {k:10} {v:4}  ({100*v/max(n_resid,1):.0f}%)")
    for (pi, ga, vv, gp, gc, sp, sc) in residual[:nshow]:
        print(f"\n  -- prob {pi}  gold={ga}  solver_pred={vv} --")
        print("   GOLD:", (" | ".join(gp))[:300], " ⊢", gc)
        print("   STU :", (" | ".join(sp))[:300], " ⊢", sc)
    return n_resid, len(recs)


if __name__ == "__main__":
    label, path = sys.argv[1], sys.argv[2]
    nshow = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    analyze(label, path, nshow)
