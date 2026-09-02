"""Deterministic ProofWriter NL -> gold FOL translator.

ProofWriter is a SYNTHETIC, TEMPLATED dataset (facts + rules generated from a formal theory), so its NL
follows a fixed closed grammar. This parser translates that grammar to FOL by RULE, not by LLM guessing —
so the 'gold' FOL is CORRECT BY CONSTRUCTION. Correctness is then PROVEN by the acceptance test: the FOL,
run through the existing fol_to_smt->z3 pipeline (CWA), must reproduce the dataset's True/False/Unknown for
all 300 problems. Any mismatch = a grammar gap to fix, not an accepted guess.

Grammar (exhaustive, verified over proofwriter_val.json):
  ENTITY  : "the bald eagle" (multi-word, lowercased->CamelConstant) OR "Charlie" (proper name)
  ATTR    : "<Ent> is <adj>"                    -> adj(Ent)
  NEG_ATTR: "<Ent> is not <adj>"                -> ¬adj(Ent)
  REL     : "<Ent> <verb> <Ent>"                -> verb(E1,E2)         (verb: chases/eats/likes/needs/sees/visits)
  NEG_REL : "<Ent> does/do not <verb0> <Ent>"   -> ¬verb(E1,E2)   ('do not' with plural 'they' in rules)
  RULE-if : "If <cond> then <concl>"            -> ∀x (cond(x) -> concl(x))  [cond may be 'A and B']
  RULE-all: "All <adj> {people|things} are <adj>" / "<Adj> {people|things} are <adj>" -> ∀x (adj(x)->adj2(x))
  In rules, 'something'/'it'/'the <ent>' are the bound variable or a constant; conjunctions via 'and'.

Emits proofwriter_gold.json in the ProverQA schema: {id,difficulty,ctx,q,gold_answer,gold_fol_premises,
gold_fol_conclusion}.  Usage: python proofwriter_gold_fol.py [--in data/proofwriter_val.json --out ...]
"""
import json, re, argparse

ATTRS = None  # discovered dynamically from data; closed vocab
REL_VERBS = {"chases", "eats", "likes", "needs", "sees", "visits"}
REL_BASE = {"chases": "chase", "eats": "eat", "likes": "like", "needs": "need", "sees": "see", "visits": "visit"}
# map 3rd-person verb to a stable predicate name (use the 3rd-person form as predicate for consistency)

def const(ent):
    """'the bald eagle' -> 'BaldEagle'; 'Charlie' -> 'Charlie'."""
    ent = ent.strip()
    ent = re.sub(r'^[Tt]he ', '', ent)
    return ''.join(w.capitalize() for w in ent.split())

def pred_attr(adj):
    return adj.strip().lower()

def pred_rel(verb):
    return verb.strip().lower()   # keep 3rd-person form (sees, eats) as the predicate symbol

# --- entity / atom regexes ---
ENT = r'(?:[Tt]he (?:\w+ )*\w+|[A-Z]\w+)'

_VERB_RE = r'(?:' + '|'.join(sorted(REL_VERBS, key=len, reverse=True)) + r')'
_VERB_BASE = {REL_BASE[v] for v in REL_VERBS}   # plural base forms: chase/eat/like/need/see/visit (for 'they')
_VERB_BASE_RE = r'(?:' + '|'.join(sorted(_VERB_BASE, key=len, reverse=True)) + r')'

def _subj(tok, var):
    """In a rule, 'something'/'it'/'they' -> the bound var; a named/the-entity -> constant."""
    tok = tok.strip()
    if var and tok.lower() in ("something", "it", "someone", "they", "the thing", "the animal"):
        return var
    return const(tok)

def parse_atom(s, var=None, subj_carry=None):
    """Parse one atom -> (fol, negated). subj_carry: for bare-adjective conjuncts in a rule condition
    (e.g. 'green' in 'something is big and green'), reuse the prior subject token."""
    s = s.strip()
    # NEG relation:  <ent> does not <verb0> <ent>  (plural 'do not' used with 'they' for var-agreement in rules)
    m = re.match(rf'^(.+?) (?:does|do) not (\w+) (.+)$', s)
    if m:
        vb = m.group(2); vb3 = vb if vb in REL_VERBS else vb + 's'
        return f"{pred_rel(vb3)}({_subj(m.group(1), var)}, {_subj(m.group(3), var)})", True
    # NEG attr:  <ent> is/are not <adj>
    m = re.match(r'^(.+?) (?:is|are) not (\w+)$', s)
    if m: return f"{pred_attr(m.group(2))}({_subj(m.group(1), var)})", True
    # ATTR:  <ent> is/are <adj>   (plural 'are' used with 'they' for var-agreement in rules)
    m = re.match(r'^(.+?) (?:is|are) (\w+)$', s)
    if m: return f"{pred_attr(m.group(2))}({_subj(m.group(1), var)})", False
    # REL:  <ent> <verb> <ent>   (verb-anchored; accept 3rd-person 'sees' and plural base 'see' for 'they')
    m = re.match(rf'^(.+?) ({_VERB_RE}|{_VERB_BASE_RE}) (.+)$', s)
    if m:
        vb = m.group(2); vb3 = vb if vb in REL_VERBS else vb + 's'   # normalize 'eat'->'eats'
        return f"{pred_rel(vb3)}({_subj(m.group(1), var)}, {_subj(m.group(3), var)})", False
    # bare negated adjective conjunct:  'not young'  (inherited subject)
    if subj_carry is not None:
        m = re.match(r'^not (\w+)$', s)
        if m: return f"{pred_attr(m.group(1))}({subj_carry})", True
    # bare adjective conjunct:  'green'  (inherited subject)
    if subj_carry is not None and re.match(r'^\w+$', s):
        return f"{pred_attr(s)}({subj_carry})", False
    raise ValueError(f"unparseable atom: {s!r}")

def parse_fact(s):
    fol, neg = parse_atom(s, var=None)
    return f"¬{fol}" if neg else fol

def _subj_of(atom_s, var):
    """Extract the subject token FOL rendering of an atom string, for carrying into bare conjuncts."""
    m = re.match(r'^(.+?) (?:is|does| ' + _VERB_RE + r')', atom_s.strip())
    head = re.match(r'^(.+?) (?:is|does not|is not|' + _VERB_RE + r')', atom_s.strip())
    return _subj(head.group(1), var) if head else var

def _conj_atoms(cond_s, var):
    """Split a rule condition on 'and', parsing each atom; bare adjectives inherit the running subject."""
    parts = re.split(r'\s+and\s+', cond_s.strip())
    fols = []; carry = None
    for p in parts:
        try:
            fol, neg = parse_atom(p, var=var, subj_carry=carry)
        except ValueError:
            fol, neg = parse_atom(p, var=var, subj_carry=carry or var)
        fols.append(f"¬{fol}" if neg else fol)
        # update carry = subject of this atom (for the next bare conjunct)
        s2 = _subj_of(p, var)
        if s2: carry = s2
    return fols

def parse_rule(s):
    """'If <cond> then <concl>' or 'All/<Adj[, adj]> <noun> are <adj>' -> ∀x (... -> ...)."""
    s = s.strip().rstrip('.')
    m = re.match(r'^If (.*?) then (.*)$', s)
    if m:
        cond_fols = _conj_atoms(m.group(1), 'x')
        cfol, cneg = parse_atom(m.group(2), var='x', subj_carry='x')
        concl = f"¬{cfol}" if cneg else cfol
        body = cond_fols[0] if len(cond_fols) == 1 else "(" + " ∧ ".join(cond_fols) + ")"
        return f"∀x ({body} → {concl})"
    # "All <adj[, adj...]> people/things/animals are [not] <adj>"  (comma = conjunction; optional negated consequent)
    m = re.match(r'^(?:All )?(.+?) (?:people|things|animals) are (not )?(\w+)$', s)
    if m:
        adjs = [a.strip() for a in re.split(r',|\s+and\s+', m.group(1)) if a.strip()]
        ante = " ∧ ".join(f"{pred_attr(a)}(x)" for a in adjs)
        ante = ante if len(adjs) == 1 else f"({ante})"
        cons = f"{pred_attr(m.group(3))}(x)"
        if m.group(2): cons = f"¬{cons}"
        return f"∀x ({ante} → {cons})"
    raise ValueError(f"unparseable rule: {s!r}")

def parse_ctx(ctx):
    premises = []
    for s in [x.strip() for x in ctx.split('.') if x.strip()]:
        # rule if: "If ... then ..." OR "<adj[, adj]> people/things/animals are [not] <adj>" (quantified)
        if s.startswith('If ') or re.search(r' (?:people|things|animals) are (?:not )?\w+$', s):
            premises.append(parse_rule(s))
        else:
            premises.append(parse_fact(s))
    return premises

def parse_conclusion(q):
    # q: "Based on ... true, false, or unknown? The dog is red."
    concl = q.split('?')[-1].strip().rstrip('.')
    return parse_fact(concl)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="data/proofwriter_val.json")
    ap.add_argument("--out", default="data/proofwriter_gold.json")
    args = ap.parse_args()
    d = json.load(open(args.inp))
    out = []; nfail = 0
    for r in d:
        try:
            prem = parse_ctx(r['ctx'])
            concl = parse_conclusion(r['q'])
            out.append({"id": r['id'], "difficulty": "proofwriter", "ctx": r['ctx'], "q": r['q'],
                        "gold_answer": r['gold_answer'], "gold_fol_premises": prem, "gold_fol_conclusion": concl})
        except Exception as e:
            nfail += 1
            if nfail <= 10: print(f"[parse-fail id={r['id']}] {type(e).__name__}: {e}")
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"[proofwriter-gold] parsed {len(out)}/{len(d)} ({nfail} failed) -> {args.out}")

if __name__ == "__main__":
    main()
