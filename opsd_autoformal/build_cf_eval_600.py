#!/usr/bin/env python3
"""
Build a SCALED counterfactual eval set (~600 pts) from the 300 ProverQA test problems to measure FAITHFUL
TRANSLATION un-gameably. For each problem we NEGATE a statement (a premise, or the conclusion), applying the
SAME negation to the gold FOL and the paired NL, then re-solve with z3. We keep edits whose verdict GENUINELY
CHANGES (orig -> new). The model at eval sees only the perturbed NL; the label is the solver verdict on the
perturbed GOLD FOL — so only a model that ACTUALLY builds the right FOL flips with it. A model that games via
"fail->Unknown" cannot track these changes.

Design decisions (per user):
 * Negation (not connective-swap) is the verdict-changer: flipping one statement in a derivation chain changes
   the answer. Mean ~5 verdict-changing negations/problem, 207/300 have >=2 — plenty for ~600.
 * Final verdict need NOT be committal (True/False): a change to Unknown is a valid, un-gameable target
   (correct translation -> Unknown; wrong translation -> some committal answer -> scored wrong).
 * EXCLUDE 'Inconsistent' (negating a premise can make the premise set self-contradictory -> everything
   derivable -> degenerate label). Also exclude 'None' (unparseable).
 * Paired NL edit REQUIRED: premise-neg negates the premise's nl2fol sentence in ctx; conclusion-neg negates
   the statement clause in q. Skip if no clean NL negation.
Output schema matches the existing CF set so rescore_cf_canonical.py / the eval path work unchanged.
"""
import json, sys, re, argparse, collections
sys.path.insert(0, "core")
from fol_to_smt import fol_to_smt
from verify import verdict as z3verdict

VALID = {"True", "False", "Unknown"}   # exclude Inconsistent / None

def solve(prem, concl):
    try:
        th, c = fol_to_smt(prem, concl)
        v, _ = z3verdict(th, c, 5.0, tolerant=True)
        return str(v)
    except Exception:
        return "None"

def neg_fol(f):
    f = f.strip()
    if f.startswith("¬"):
        inner = f[1:].strip()
        return inner[1:-1].strip() if inner.startswith("(") and inner.endswith(")") else inner
    return f"¬({f})"

# neg->pos toggles (removing a "not" is always grammatical)
_UNNEG = [(r"\bdoes not\b", "does"), (r"\bdo not\b", "do"), (r"\bis not\b", "is"), (r"\bare not\b", "are"),
          (r"\bcannot\b", "can"), (r"\bcan not\b", "can"), (r"\bwill not\b", "will"),
          (r"\bdoesn't\b", "does"), (r"\bisn't\b", "is"), (r"\baren't\b", "are"), (r"\bwon't\b", "will"),
          (r"\bdoes not have\b", "has"), (r"\bdo not have\b", "have")]
# pos->neg: ONLY where inserting negation is grammatical. "has/have + NOUN" -> "does/do not have"
# (NOT "has not NOUN"); modal/copula "is/are/can/will" -> "is not/..."; "does/do V" -> "does/do not V".
def nl_negate(s):
    """Grammatical polarity toggle. Returns (new, changed). Conservative: skip if no clean form."""
    for pat, repl in _UNNEG:
        if re.search(pat, s, re.I):
            return re.sub(pat, repl, s, count=1, flags=re.I), True
    # pos->neg, grammatical insertions only:
    m = re.search(r"\b(is|are|was|were|can|will|would|should)\b", s, re.I)
    if m:
        i = m.end(); return s[:i] + " not" + s[i:], True
    m = re.search(r"\bhas\b", s, re.I)   # "X has Y" -> "X does not have Y"
    if m: return s[:m.start()] + "does not have" + s[m.end():], True
    m = re.search(r"\bhave\b", s, re.I)  # "X have Y" -> "X do not have Y"
    if m: return s[:m.start()] + "do not have" + s[m.end():], True
    m = re.search(r"\b(does|do)\s+(\w+)", s, re.I)  # "X does V" -> "X does not V"
    if m: return s[:m.start(1)] + m.group(1) + " not " + m.group(2) + s[m.end(2):], True
    return s, False   # no clean grammatical negation -> skip this premise (validity over quantity)

_PREAMBLE = re.compile(r"(.*?\btrue,?\s*false,?\s*or\s+uncertain\?\s*)(.*)", re.I | re.S)
def negate_q(q):
    m = _PREAMBLE.match(q)
    head, stmt = (m.group(1), m.group(2)) if m else ("", q)
    ns, ok = nl_negate(stmt.strip())
    return (head + ns) if ok else q, ok

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="data/proverqa_test.json")
    ap.add_argument("--out", default="data/proverqa_cf_eval_600.json")
    ap.add_argument("--per", type=int, default=2)
    a = ap.parse_args()
    D = json.load(open(a.test))
    out, stats = [], collections.Counter()

    for r in D:
        oid = r["id"]; ctx = r["ctx"]; q = r["q"]
        prem = list(r["gold_fol_premises"]); concl = r["gold_fol_conclusion"]
        n2f = r.get("nl2fol", {}) or {}
        fol2nl = {v: k for k, v in n2f.items()} if isinstance(n2f, dict) else {}
        orig = solve(prem, concl)
        if orig not in VALID: continue
        cands = []   # dict(edit_type,is_concl,q,ctx,prem,concl,verdict)

        # (A) conclusion negation (FOL conclusion + NL statement in q)
        nq, ok = negate_q(q)
        if ok:
            v = solve(prem, neg_fol(concl))
            if v in VALID and v != orig:
                cands.append(dict(edit_type="concl_neg", is_concl=True, q=nq, ctx=ctx,
                                  prem=prem, concl=neg_fol(concl), verdict=v))

        # (B) premise negation — ONLY for SIMPLE ATOMIC premises. Negating a COMPOUND premise (xor/→/∧/∨)
        # in FOL is ¬(A op B), but inserting "not" into its NL sentence yields GARBLED English that does NOT
        # correspond to the whole-formula negation (e.g. "Liv is not either conscious or indifferent, but not
        # both"). The model then faithfully translates the broken sentence and is wrongly penalized. So we
        # RESTRICT premise-neg to atoms: "X is Y" <-> pred(X); negation "X is not Y" <-> ¬pred(X) is clean.
        _COMPOUND = ("⊕", "∨", "∧", "→", "↔", "∀", "∃")
        for i in range(len(prem)):
            p = prem[i]
            if p not in fol2nl: continue
            if any(op in p for op in _COMPOUND): continue      # skip compound premises (broken NL negation)
            nl_old = fol2nl[p]
            if nl_old not in ctx: continue
            nl_new, ok = nl_negate(nl_old)
            if not ok: continue
            np = list(prem); np[i] = neg_fol(p)
            v = solve(np, concl)
            if v in VALID and v != orig:
                cands.append(dict(edit_type="prem_neg", is_concl=False, q=q,
                                  ctx=ctx.replace(nl_old, nl_new, 1), prem=np, concl=concl, verdict=v))

        # keep <=per, prefer verdict + edit-type diversity
        keep = []
        seen_v = set()
        for c in cands:                       # first pass: one per distinct verdict
            if c["verdict"] not in seen_v and len(keep) < a.per:
                keep.append(c); seen_v.add(c["verdict"])
        for c in cands:                       # fill remaining
            if len(keep) < a.per and c not in keep: keep.append(c)

        for j, c in enumerate(keep):
            nc = dict(r)
            nc["id"] = f"{oid}_cf{j}"; nc["orig_id"] = oid
            nc["q"] = c["q"]; nc["ctx"] = c["ctx"]
            nc["gold_fol_premises"] = c["prem"]; nc["gold_fol_conclusion"] = c["concl"]
            nc["gold_answer"] = c["verdict"]; nc["orig_answer"] = orig
            nc["edit_type"] = c["edit_type"]; nc["is_concl"] = c["is_concl"]
            out.append(nc); stats[f"{c['edit_type']}:{orig}->{c['verdict']}"] += 1

    json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(f"built {len(out)} verdict-changing CF points from {len(D)} problems -> {a.out}")
    print("problems covered:", len(set(x["orig_id"] for x in out)), "/", len(D))
    print("CF gold dist:", dict(collections.Counter(x["gold_answer"] for x in out)))
    print("edit types:", dict(collections.Counter(x["edit_type"] for x in out)))
    print("committal (True/False) subset:", sum(1 for x in out if x["gold_answer"] in ("True","False")))
    print("transitions:", dict(collections.Counter(stats).most_common(12)))

if __name__ == "__main__":
    main()
