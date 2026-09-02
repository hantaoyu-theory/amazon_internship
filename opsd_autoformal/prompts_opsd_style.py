"""OPSD-PAPER-ALIGNED prompts for NL->FOL privileged self-distillation (DRAFT — not wired in yet).

Fully mirrors Zhao et al. (arXiv:2601.18734) single-prompt shape, user-specified 2026-07-28:
  "Problem: Autoformalize the following statements and question into first-order logic. <task/output spec>
   <NL statements> ; Statement/question to formalize: <q>
   Here is a <reference solution | skeleton of the solution | predicate set of the solution |
   reference reasoning to obtain the solution>: <content>.
   After understanding the hint, please try to translate the statements and question to first-order
   logic using your own approach with reasoning below:
   Answer:"
Design choices (user-confirmed):
  - NO separate system turn — the task/output spec is folded INTO the Problem (single user message).
  - gold/skeleton reference blocks KEEP the final `⊢ <conclusion>` line.
  - ladder reference = the +1-size author's FULL post-"Answer:" output (their whole reasoning + fol block).
  - base/student/eval = same intro+spec, NO 'Here is a ...' hint block.
SOLVER CONTRACT (kept in the Problem spec, else z3 can't parse): output a ```fol``` block, one formula per
premise, ending with a final `⊢ <conclusion>` line.
"""
import sys, os, re
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "opsd_core"))

def _skeletonize(*a, **k):   # lazy import to avoid circular import when collator imports this module
    from proverqa_collator import _skeletonize as f
    return f(*a, **k)

def _vocab(*a, **k):
    from proverqa_collator import _vocab as f
    return f(*a, **k)

# Task + output-contract, folded into the Problem line (no separate SYSTEM message).
# v2 (user-locked 2026-07-28): drop the "Do NOT decide truth ... just translate" clause and present the
# conclusion as a bare STATEMENT (not "is it true/false/uncertain?") — the solve-mode framing that made
# every privilege reason about entailment instead of translation (see gold dropping the ¬ on id=487).
_SPEC = ("Problem: Autoformalize the following statements and question into first-order logic (FOL). "
         "Reason step by step, then output ONE ```fol ... ``` block: one FOL formula per premise (one per "
         "line), then a final line `⊢ <conclusion-FOL>` for the statement. Use ∀ ∃ ∧ ∨ ¬ → ↔ ⊕, predicates "
         "like likes(Alice, Bob), capitalized constants.")

def _strip_question(q):
    """ProverQA q = 'Based on the above information, is the following statement true, false, or uncertain?
    <STATEMENT>'. Keep only <STATEMENT> so the conclusion reads as a thing to TRANSLATE, not to SOLVE."""
    m = re.search(r'true,?\s*false,?\s*or uncertain\?\s*(.*)$', q, re.I | re.S)
    return (m.group(1).strip() if m else q.strip())

def _closer(refnoun):  # refnoun matches the privilege, e.g. "gold solution", "skeleton", "predicate list"
    return (f"\n\nAfter understanding the {refnoun}, please try to translate the statements and question to "
            "first-order logic using your own approach with reasoning below:\nAnswer:")
_CLOSER_NOHINT = ("\n\nPlease translate the statements and question to first-order logic with reasoning "
                  "below:\nAnswer:")

def _body(ctx, q):
    return f"{_SPEC}\n\nStatements:\n{ctx}\n\nQuestion: {_strip_question(q)}"

# ---- STUDENT / BASE / EVAL (no hint) ----
def user_base(ctx, q):
    return _body(ctx, q) + _CLOSER_NOHINT

# ---- PRIVILEGED (OPSD-aligned: "Here is a <ref-kind> for your reference: <content>" + mode-matched closer) ----
def user_priv_gold(ctx, q, gp, gc):
    ref = "\n".join(gp) + f"\n⊢ {gc}"
    return _body(ctx, q) + f"\n\nHere is the gold solution for your reference:\n{ref}" + _closer("gold solution")

def user_priv_skeleton(ctx, q, gp, gc):
    skel = _skeletonize(gp, gc)   # keeps the ⊢ conclusion line, names hidden P1,P2,…
    return _body(ctx, q) + f"\n\nHere is the skeleton of the gold solution for your reference (predicate names hidden as P1,P2,…):\n{skel}" + _closer("skeleton")

def user_priv_vocab(ctx, q, gp, gc):
    return _body(ctx, q) + f"\n\nHere is the predicate list of the gold solution for your reference:\n{_vocab(gp, gc)}" + _closer("predicate list")

def user_priv_mapping(ctx, q, gp, gc):
    # MAPPING = gold FOL aligned per NL sentence (same info as gold, presented compositionally).
    sents = [s for s in re.split(r'(?<=[.])\s+', ctx.strip()) if s.strip()]
    lines = [f'  "{s}"  ->  {f}' for s, f in zip(sents, gp)]
    lines += [f'  (additional premise)  ->  {f}' for f in gp[len(sents):]]
    lines.append(f'  "{_strip_question(q)}"  ->  ⊢ {gc}')
    mapping = "\n".join(lines)
    return _body(ctx, q) + f"\n\nHere is the gold solution for your reference, aligned sentence by sentence:\n{mapping}" + _closer("gold solution")

def user_priv_ladder(ctx, q, author_full_text):
    # author_full_text = the +1-size model's FULL output after "Answer:" (its whole reasoning + ```fol``` block).
    return _body(ctx, q) + f"\n\nHere is reference reasoning to obtain the gold solution for your reference:\n{author_full_text}" + _closer("reference reasoning")
