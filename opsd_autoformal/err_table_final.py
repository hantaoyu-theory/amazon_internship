#!/usr/bin/env python3
"""Lean, EXCLUSIVE error decomposition (ProverQA), Vampire-scored. Each wrong rollout is attributed to
ONE primary defect by priority, so the columns SUM to %Wrong and 'other' is the explicit semantic
remainder (well-formed FOL, correct counts, wrong meaning). Per-row Vampire verdicts are cached under
/tmp/vampverd so re-tweaking the bucket set is instant.

Buckets (priority order), all as % of the N=2400 rollouts per cell:
  unparseable  no ```fol``` block (extract_fol None; incl. truncation / solver-unusable output)
  XOR->OR      gold has more ⊕ than student (dropped/rewrote exclusivity -> can't prove -> Unknown)
  forall-drop  student has fewer ∀ than gold (dropped a universal rule -> chain breaks)
  forall-scope student kept the ∀ but mis-scoped its body (ungrouped antecedent under the quantifier)
  extra-prem   student copied the CONCLUSION in as a premise (begs the question -> spurious True/False)
  negation     ¬ count differs from gold (polarity flip / dropped-or-added ¬)
  other        none of the above -> semantic/grounding error (wrong predicate, swapped args, ∧/∨ swap, ...)

Usage: FOL_PROVER=./bin/vampire python3 err_table_final.py '<json {label:path}>'"""
import json, sys, os, re
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "core"))
from verify import extract_fol
from fol_to_tptp import verdict_e
from err_table import prec_flags, marks

VCACHE = "/tmp/vampverd"; os.makedirs(VCACHE, exist_ok=True)
T = json.load(open("data/proverqa_test.json"))
GM = [marks(r["gold_fol_premises"], r.get("gold_fol_conclusion", "") or "") for r in T]
GP = [r["gold_fol_premises"] for r in T]


def _vamp_row(row):
    g = str(row.get("gold_answer")); prem, concl = extract_fol(row.get("full_text", ""))
    if concl is None:
        return [0, "NOFOL"]
    try:
        v, _ = verdict_e(prem, concl, timeout=3); return [int(str(v) == g), str(v)]
    except Exception:
        return [0, "ERR"]


def get_verdicts(path):
    recs = [json.loads(l) for l in open(path)]
    cp = os.path.join(VCACHE, os.path.basename(path) + ".verd.json")
    if os.path.exists(cp):
        v = json.load(open(cp))
        if len(v) == len(recs):
            return recs, v
    with ProcessPoolExecutor(max_workers=160) as ex:
        v = list(ex.map(_vamp_row, recs, chunksize=8))
    json.dump(v, open(cp, "w"))
    return recs, v


def _n(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def bucket(row, g, gold_prem):
    prem, concl = extract_fol(row["full_text"])
    if prem is None:
        return "unparseable"
    sm = marks(prem, concl)
    if g["xor"] > sm["xor"]:
        return "XOR->OR"
    fp, _ = prec_flags(prem, concl)
    if fp and sm["fa"] > 0:
        return "forall-scope"
    if concl and _n(concl) and any(_n(p) == _n(concl) for p in prem):
        return "extra-prem"
    return "other"          # dropped-∀, negation, ∨/∧-swap, wrong-grounding, ... (all folded in)


CATS = ["unparseable", "XOR->OR", "forall-scope", "extra-prem", "other"]


def decomp(path):
    recs, verd = get_verdicts(path); S = len(recs) // len(T)
    C = {c: 0 for c in CATS}; n_ok = 0
    for i, r in enumerate(recs):
        if verd[i][0]:
            n_ok += 1; continue
        pi = i // S
        C[bucket(r, GM[pi], GP[pi])] += 1
    N = len(recs)
    return dict(N=N, acc=100 * n_ok / N, n_err=N - n_ok, C=C)


if __name__ == "__main__":
    cells = json.loads(sys.argv[1])
    rows = [(lbl, decomp(p)) for lbl, p in cells.items() if os.path.exists(p)]
    w = max(len(l) for l, _ in rows) + 1
    hdr = f"{'cell':<{w}}{'Acc':>7}{'%Wrong':>8}" + "".join(f"{c:>14}" for c in CATS)
    print(hdr); print("-" * len(hdr))
    for lbl, d in rows:
        N = d["N"]
        print(f"{lbl:<{w}}{d['acc']:>6.1f}%{100*d['n_err']/N:>7.1f}%"
              + "".join(f"{100*d['C'][c]/N:>13.1f}%" for c in CATS))
    # per-column peak across cells -> shows which columns actually carry mass
    print(f"{'PEAK % across cells':<{w}}{'':>7}{'':>8}"
          + "".join(f"{max(100*d['C'][c]/d['N'] for _, d in rows):>12.1f}%" for c in CATS))
    print(f"\n(EXCLUSIVE priority buckets, % of N={rows[0][1]['N']} -> the {len(CATS)} columns SUM to %Wrong. "
          f"'other' = dropped-∀ / negation / ∨-∧ swap / wrong-grounding, folded in.)")
