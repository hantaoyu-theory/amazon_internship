#!/usr/bin/env python3
"""Refined per-cell error table (ProverQA). Columns requested:

  Acc  #Wrong  unparseable  coref-split  XOR->OR  for-all-par  XOR-par  for-all-miss

All bucket columns are reported as % of #Wrong (independent flags — a wrong rollout can
exhibit several, so they DO NOT sum to 100). Definitions:

  unparseable   extract_fol -> None (no parseable ```fol``` block; includes truncation)
  coref-split   split_groups (>=2 cosmetic spellings of one symbol collide) — self-inconsistent
  XOR->OR       gold has MORE ⊕ than the student  (⊕ dropped / rewritten as ∨) — semantic loss
  for-all-par   student KEEPS a ∀ but mis-scopes its body: a ∨/∧/⊕ sits at the SAME paren-depth
                as a → (ungrouped antecedent), e.g. `∀x (A ∨ B → C)` vs gold `∀x ((A ∨ B) → C)`
  XOR-par       student KEEPS the ⊕ (xor count >= gold) but the ⊕ is mis-grouped: a ⊕ at the same
                paren-depth as an adjacent → (precedence error involving ⊕, not a drop)
  for-all-miss  student has FEWER ∀ than gold (a universally-quantified rule dropped entirely)

Depth scan: only structural precedence flags (par) need it; drop/coref/parse are count-based.
Positional join rec[k*S .. k*S+S-1] == test[k] (S = rows/len(test))."""
import json, sys, os, glob
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "core"))
from verify import extract_fol
from error_decomp import marks, split_groups

CONN = "∨∧⊕"


def prec_flags(prem, concl):
    """(fa_par, xor_par): does any line put a connective ungrouped at the same depth as a →?
    fa_par restricted to lines carrying ∀/∃; xor_par when that ungrouped connective is ⊕."""
    fa_par = xor_par = False
    for ln in list(prem) + ([concl] if concl else []):
        has_q = ("∀" in ln) or ("∃" in ln)
        toks = []                                   # (char, depth) for connectives/arrows in order
        depth = 0
        for ch in ln:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            elif ch == "→" or ch in CONN:
                toks.append((ch, depth))
        for i, (c, d) in enumerate(toks):
            if c != "→":
                continue
            # scan left within the same paren group (stop once depth drops below d)
            j = i - 1
            while j >= 0 and toks[j][1] >= d:
                cj, dj = toks[j]
                if dj == d and cj in CONN:           # connective ungrouped alongside this →
                    if has_q:
                        fa_par = True
                    if cj == "⊕":
                        xor_par = True
                j -= 1
    return fa_par, xor_par


def decomp(path, T):
    recs = [json.loads(l) for l in open(path)]
    n = len(T); assert len(recs) % n == 0, f"{path}: {len(recs)} not divisible by {n}"
    S = len(recs) // n
    gm = [marks(r["gold_fol_premises"], r.get("gold_fol_conclusion", "") or "") for r in T]
    B = dict(unparseable=0, coref=0, xor2or=0, fa_par=0, xor_par=0, fa_miss=0)
    n_err = n_ok = 0
    for i, r in enumerate(recs):
        if r["answer_correct"]:
            n_ok += 1; continue
        n_err += 1; pi = i // S
        prem, concl = extract_fol(r["full_text"])
        if prem is None:
            B["unparseable"] += 1; continue
        sm = marks(prem, concl); g = gm[pi]
        if split_groups(prem, concl):
            B["coref"] += 1
        if g["xor"] > sm["xor"]:
            B["xor2or"] += 1
        if sm["fa"] < g["fa"]:
            B["fa_miss"] += 1
        fp, xp = prec_flags(prem, concl)
        if fp and sm["fa"] > 0:
            B["fa_par"] += 1
        if xp and sm["xor"] >= g["xor"] and g["xor"] > 0:
            B["xor_par"] += 1
    return dict(N=len(recs), n_ok=n_ok, n_err=n_err, acc=100 * n_ok / len(recs), B=B)


ORDER = ["unparseable", "coref", "xor2or", "fa_par", "xor_par", "fa_miss"]
HEAD = {"unparseable": "unparseable", "coref": "coref-split", "xor2or": "XOR→OR",
        "fa_par": "∀-par", "xor_par": "XOR-par", "fa_miss": "∀-miss"}

if __name__ == "__main__":
    T = json.load(open("data/proverqa_test.json"))
    cells = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    rows = []
    for name, path in cells.items():
        if not os.path.exists(path):
            print(f"  MISSING {name}: {path}", file=sys.stderr); continue
        d = decomp(path, T); rows.append((name, d))
    w = max((len(n) for n, _ in rows), default=12) + 1
    hdr = f"{'cell':<{w}}{'Acc':>6}{'#Wrong':>8}" + "".join(f"{HEAD[k]:>13}" for k in ORDER)
    print(hdr); print("-" * len(hdr))
    for name, d in rows:
        ne = d["n_err"] or 1
        cells_s = "".join(f"{100*d['B'][k]/ne:>12.0f}%" for k in ORDER)
        print(f"{name:<{w}}{d['acc']:>5.1f}%{d['n_err']:>8}" + cells_s)
    print(f"\n(bucket cols = % of #Wrong; independent flags, do NOT sum to 100. n_samples/prob varies: "
          f"base=1, trained=8.)")
