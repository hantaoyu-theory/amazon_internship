#!/usr/bin/env python3
"""Section-2 error analysis: coref-split & XOR->OR mechanisms.

Reuses core.verify.extract_fol + positional test-join (rec[k*S..]==test[k]).
Detectors (validated to reproduce the doc's gold 3x3 trend):
  * XOR->OR   : gold has more (X)OR ⊕ than student rendered  (gold_xor > student_xor).
                Reproduces doc almost exactly (SFT 542/300/361 vs doc 581/295/367).
  * coref-split (edit1): student's own fol has >=2 distinct predicate FUNCTORS whose
                normalized forms (lower, strip non-alnum) are edit-distance<=1 apart
                -> "same predicate, different names" (is_good/isgood, understand/understands).
                Absolute # is detector-dependent; the OPD>>SFT trend is robust.
  * splits_per: mean number of such split-groups per wrong rollout (inconsistency magnitude).
  * for-all-miss: gold has more ∀ than student (dropped a universal).
  * ⊕-retention: sum min(student⊕,gold⊕)/sum gold⊕ over XOR-gold rollouts (ability to emit ⊕).

Usage:
  section2_analysis.py --rollout name=path.jsonl [...] --trace name=path.jsonl [...]
"""
import json, sys, os, re, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "core"))
from verify import extract_fol  # noqa: E402

FUNC = re.compile(r'([a-z][A-Za-z0-9_]*)\s*\(')
def functors(prem, concl):
    t = "\n".join(prem) + "\n" + (concl or "")
    return [m.group(1) for m in FUNC.finditer(t)]
def _norm(w): return re.sub(r'[^a-z0-9]', '', w.lower())
def _lev1(a, b):
    if abs(len(a) - len(b)) > 1: return False
    dp = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev = dp[0]; dp[0] = i
        for j in range(1, len(b) + 1):
            cur = dp[j]; dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (a[i - 1] != b[j - 1])); prev = cur
    return dp[len(b)] <= 1
def split_groups(prem, concl):
    """distinct functors that collide under norm-edit<=1 -> list of {variants}."""
    fl = sorted(set(functors(prem, concl)))
    nf = {f: _norm(f) for f in fl}
    groups, used = [], set()
    for i, a in enumerate(fl):
        if a in used: continue
        grp = {a}
        for b in fl[i + 1:]:
            if b in used: continue
            if _lev1(nf[a], nf[b]): grp.add(b)
        if len(grp) > 1:
            groups.append(grp); used |= grp
    return groups

def marks(prem, concl):
    t = "\n".join(prem) + "\n" + (concl or "")
    return t.count('⊕'), t.count('∀')

def analyze_rollout(path, T):
    recs = [json.loads(l) for l in open(path)]
    S = len(recs) // len(T)
    d = dict(N=len(recs), S=S, nok=0, nwrong=0, unpars=0, coref=0, splits=0,
             xor2or=0, famiss=0, sx=0, gx=0)
    for i, r in enumerate(recs):
        if r["answer_correct"]:
            d["nok"] += 1; continue
        d["nwrong"] += 1
        g = T[i // S]; gp = g["gold_fol_premises"]; gc = g.get("gold_fol_conclusion", "") or ""
        gx, gf = marks(gp, gc)
        ps, cs = extract_fol(r["full_text"])
        if ps is None:
            d["unpars"] += 1; continue
        sx, sf = marks(ps, cs)
        grps = split_groups(ps, cs)
        if grps: d["coref"] += 1; d["splits"] += len(grps)
        if gx > sx: d["xor2or"] += 1
        if gf > sf: d["famiss"] += 1
        if gx: d["sx"] += min(sx, gx); d["gx"] += gx
    d["acc"] = 100 * d["nok"] / d["N"]
    d["xret"] = 100 * d["sx"] / d["gx"] if d["gx"] else 0
    return d

def analyze_trace(path):
    """teacher trace: internal coref (should be ~0) + ⊕-retention + acc."""
    recs = [json.loads(l) for l in open(path)]
    d = dict(N=len(recs), coref=0, sx=0, gx=0, corr=0, parsed=0)
    for r in recs:
        gp = r["gold_fol_premises"]; gc = r.get("gold_fol_conclusion", "") or ""
        gx, _ = marks(gp, gc)
        d["corr"] += int(r.get("answer_correct", False))
        ps, cs = extract_fol(r["full_text"])
        if ps is None: continue
        d["parsed"] += 1
        if split_groups(ps, cs): d["coref"] += 1
        sx, _ = marks(ps, cs)
        if gx: d["sx"] += min(sx, gx); d["gx"] += gx
    d["xret"] = 100 * d["sx"] / d["gx"] if d["gx"] else 0
    d["acc"] = 100 * d["corr"] / d["N"]
    d["coref_pct"] = 100 * d["coref"] / d["parsed"] if d["parsed"] else 0
    return d

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="data/proverqa_test.json")
    ap.add_argument("--rollout", action="append", default=[])
    ap.add_argument("--trace", action="append", default=[])
    a = ap.parse_args()
    T = json.load(open(a.test))
    if a.rollout:
        print(f"{'cell':26}{'acc':>6}{'#wrong':>7}{'unpars':>7}{'coref':>7}{'spl/w':>7}{'XOR→OR':>8}{'faMiss':>7}{'⊕ret':>7}")
        for spec in a.rollout:
            nm, p = spec.split("=", 1)
            if not os.path.exists(p): print(f"{nm:26}  MISSING {p}"); continue
            d = analyze_rollout(p, T)
            spw = d["splits"] / d["nwrong"] if d["nwrong"] else 0
            print(f"{nm:26}{d['acc']:>6.1f}{d['nwrong']:>7}{d['unpars']:>7}{d['coref']:>7}{spw:>7.2f}{d['xor2or']:>8}{d['famiss']:>7}{d['xret']:>6.0f}%")
    if a.trace:
        print(f"\n{'trace':16}{'acc':>6}{'coref%':>8}{'⊕ret':>7}")
        for spec in a.trace:
            nm, p = spec.split("=", 1)
            if not os.path.exists(p): print(f"{nm:16}  MISSING"); continue
            d = analyze_trace(p)
            print(f"{nm:16}{d['acc']:>6.1f}{d['coref_pct']:>7.1f}%{d['xret']:>6.0f}%")
