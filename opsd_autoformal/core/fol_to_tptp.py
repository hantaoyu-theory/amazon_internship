"""FOL -> TPTP FOF, for scoring with a COMPLETE first-order prover (E / eprover) instead of z3.
z3 is incomplete on quantified FOL (heuristic quantifier instantiation -> spurious Unknown); E is
refutation-complete for FOL entailment, so it resolves the ∀-chaining cases z3 leaves Unknown.

Reuses the FOL parser from fol_to_smt (same AST). Only the RENDER + the verdict backend differ.
TPTP FOF conventions (opposite of our surface FOL):
  - VARIABLES must be UPPERCASE (X, Y, ...)  <- our bound vars are lowercase (x)
  - functor/predicate/constant names must be lowercase-alnum starting lowercase
We track the set of bound variables per formula and uppercase exactly those; everything else is a
lowercase functor/constant. Predicates and constants share TPTP's untyped term space, so the
predicate-as-entity collision (dumpus(wumpus)) is fine here (no sort clash like SMT had).
"""
import re, subprocess, tempfile, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fol_to_smt import _tokenize, P   # reuse tokenizer + recursive-descent parser (same AST)

PROVER = os.environ.get("FOL_PROVER", "/home/ubuntu/hantaoyu/opsd_autoformal/bin/vampire")

def _san(name):
    # TPTP lowercase functor/predicate/constant: lowercase first char, keep alnum/underscore
    n = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if not n: n = "c"
    if not n[0].islower():
        n = n[0].lower() + n[1:] if n[0].isalpha() else "c_" + n
    return n

def _render(node, bound):
    """Render an AST node to a TPTP FOF term/formula. `bound` = set of variable names bound above."""
    t = node[0]
    if t in ("forall", "exists"):
        _, v, body = node
        q = "!" if t == "forall" else "?"
        V = v.upper()
        return f"({q} [{V}] : {_render(body, bound | {v})})"
    if t == "not":
        return f"(~ {_render(node[1], bound)})"
    if t == "and":
        return f"({_render(node[1], bound)} & {_render(node[2], bound)})"
    if t == "or":
        return f"({_render(node[1], bound)} | {_render(node[2], bound)})"
    if t == "xor":
        # A xor B  ==  (A | B) & ~(A & B)   (TPTP has <~> but be explicit)
        a, b = _render(node[1], bound), _render(node[2], bound)
        return f"(({a} | {b}) & ~({a} & {b}))"
    if t == "->":
        return f"({_render(node[1], bound)} => {_render(node[2], bound)})"
    if t == "<->":
        return f"({_render(node[1], bound)} <=> {_render(node[2], bound)})"
    if t == "app":
        _, name, args = node
        p = _san(name)
        if not args:
            return p
        return f"{p}(" + ",".join(_render_term(a, bound) for a in args) + ")"
    if t == "eq":
        # first-order equality — TPTP FOF has '=' natively (Vampire's strength for CSP/Zebra FOL)
        return f"({_render_term(node[1], bound)} = {_render_term(node[2], bound)})"
    raise ValueError(t)

def _render_term(node, bound):
    if node[0] == "var":
        v = node[1]
        return v.upper() if v in bound else _san(v)   # bound var -> uppercase; else lowercase const
    _, name, args = node   # fapp
    p = _san(name)
    return f"{p}(" + ",".join(_render_term(a, bound) for a in args) + ")" if args else p

def _parse(fol):
    return P(_tokenize(fol)).parse()

def fol_to_tptp(premise_fols, conclusion_fol):
    """Return a TPTP problem string: premises as axioms, conclusion as a conjecture."""
    lines = []
    for i, f in enumerate(premise_fols):
        if not f.strip():
            continue
        ast = _parse(f)
        lines.append(f"fof(ax{i}, axiom, {_render(ast, set())}).")
    cast = _parse(conclusion_fol)
    lines.append(f"fof(goal, conjecture, {_render(cast, set())}).")
    return "\n".join(lines)

def _run_prover(tptp, timeout=5.0):
    """Run Vampire on a TPTP problem. Returns the SZS status word: 'Theorem' (conjecture proved/
    entailed), 'CounterSatisfiable'/'Satisfiable' (not entailed), or 'Timeout'/'GaveUp'/error."""
    with tempfile.NamedTemporaryFile("w", suffix=".p", delete=False) as fh:
        fh.write(tptp); path = fh.name
    try:
        r = subprocess.run([PROVER, "--input_syntax", "tptp", "-t", f"{int(timeout)}", path],
                           capture_output=True, text=True, timeout=timeout + 5)
        out = r.stdout + r.stderr
        m = re.search(r"SZS status (\w+)", out)
        return m.group(1) if m else "Unknown"
    except subprocess.TimeoutExpired:
        return "Timeout"
    except Exception as e:
        return f"error:{type(e).__name__}"
    finally:
        try: os.unlink(path)
        except OSError: pass

def verdict_e(premise_fols, conclusion_fol, timeout=5.0):
    """3-way verdict via E dual-run (mirrors z3 verdict_of): prove C -> True; prove ¬C -> False; else Unknown.
    Returns (verdict, detail). verdict in {True, False, Unknown, None}."""
    try:
        tptp_pos = fol_to_tptp(premise_fols, conclusion_fol)
        tptp_neg = fol_to_tptp(premise_fols, f"¬({conclusion_fol})")
    except Exception as e:
        return None, {"err": f"parse:{type(e).__name__}"}
    pos = _run_prover(tptp_pos, timeout)   # Theorem => premises ⊢ C
    neg = _run_prover(tptp_neg, timeout)   # Theorem => premises ⊢ ¬C
    # ContradictoryAxioms = premises themselves are inconsistent (prover proves anything) -> Inconsistent
    if "ContradictoryAxioms" in (pos, neg):
        return "Inconsistent", {"pos": pos, "neg": neg}
    if pos == "Theorem" and neg != "Theorem":
        return "True", {"pos": pos, "neg": neg}
    if neg == "Theorem" and pos != "Theorem":
        return "False", {"pos": pos, "neg": neg}
    if pos == "Theorem" and neg == "Theorem":
        return "Inconsistent", {"pos": pos, "neg": neg}
    return "Unknown", {"pos": pos, "neg": neg}
