"""Logical-equivalence check (model FOL vs gold FOL) via Vampire — a STRONGER faithfulness metric than
verdict-matching. verdict-matching only asks "does the model reach the right True/False/Unknown"; equivalence
asks "is the model's TRANSLATION logically the same as the gold translation" (catches models that get the
right answer via a wrong-but-coincidentally-consistent formalization).

Reuses fol_to_tptp's renderer (now that fol_to_smt.P is fixed for uppercase vars, both paths are correct).
Equivalence of two formula SETS A, B := (⋀A ⊨ ⋀B) AND (⋀B ⊨ ⋀A), each direction one Vampire call.
"""
import re, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fol_to_tptp import _parse, _render, _run_prover


def _entails(axioms_fols, goal_fols, timeout=5.0):
    """Does the conjunction of axioms_fols entail the conjunction of goal_fols? (Vampire: SZS Theorem)."""
    lines = []
    for i, f in enumerate(axioms_fols):
        if f and f.strip():
            lines.append(f"fof(ax{i}, axiom, {_render(_parse(f), set())}).")
    goals = [_render(_parse(f), set()) for f in goal_fols if f and f.strip()]
    if not goals:
        return False
    conj = goals[0] if len(goals) == 1 else "(" + " & ".join(goals) + ")"
    lines.append(f"fof(goal, conjecture, {conj}).")
    return _run_prover("\n".join(lines), timeout) == "Theorem"


def equiv(model_prem, model_concl, gold_prem, gold_concl, timeout=5.0):
    """Logical equivalence of (model premises+conclusion) vs (gold premises+conclusion).
    Returns (is_equiv: bool, detail). Equivalence = mutual entailment of the full formula sets.
    A model translation counts as FAITHFUL iff its FOL is logically equivalent to gold's FOL."""
    try:
        M = list(model_prem) + ([model_concl] if model_concl else [])
        G = list(gold_prem) + ([gold_concl] if gold_concl else [])
        if not M or not G:
            return False, {"err": "empty"}
        fwd = _entails(M, G, timeout)      # model ⊨ gold
        bwd = _entails(G, M, timeout)      # gold  ⊨ model
        return (fwd and bwd), {"model_entails_gold": fwd, "gold_entails_model": bwd}
    except Exception as e:
        return False, {"err": f"{type(e).__name__}:{str(e)[:60]}"}
