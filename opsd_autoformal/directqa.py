"""DIRECT-QA task module: read the NL problem (premises + statement) and state the verdict
True/False/Unknown DIRECTLY — NO FOL, NO z3/Vampire ("like prior work"). Mirrors the kk_task.py
interface so the existing gen/train/eval pipeline runs UNCHANGED under DIRECTQA=1; only the prompt
(no 'formalize'), the gold content (verdict, not FOL), and the scorer (verdict match, no solver) differ.

Privilege analogs (parallel to the autoformalization gold/base):
  base : teacher sees only the problem (premises + statement).                        [pure capability]
  gold : teacher is shown the correct VERDICT and reasons to justify it (STaR-style), WITHOUT saying
         it was shown the answer -> distillable to a student that never sees it.
Everything else (BARE_STMT, temps, 8192 budget, 8-sample eval, LoRA/steps/objective) is identical to
the autoformalization runs — this is the verifier-form-strictness control (does OPD's liability survive
removing the solver-checked structured output?).

Data = the SAME ProverQA/ProofWriter files (ctx, q, gold_answer); no dataset generation needed.
"""
import os, re

SYSTEM_QA = (
    "You are given PREMISES and a STATEMENT. Using ONLY the premises, decide whether the statement "
    "is True (it follows), False (its negation follows), or Unknown (neither can be determined). "
    "Think step by step, then end with a final line that is exactly one of:\n"
    "ANSWER: True\nANSWER: False\nANSWER: Unknown"
)


def _strip_q(q):
    """BARE_STMT=1: drop ProverQA's 'is the following statement true, false, or uncertain?' preamble so
    STATEMENT is the bare claim (the SYSTEM text supplies the verdict framing). Byte-identical logic to
    gen.py / train_common._strip_q, so BARE_STMT behaves the same as the autoformalization runs."""
    if os.environ.get("BARE_STMT") != "1":
        return q
    m = re.search(r'true,?\s*false,?\s*or uncertain\?\s*(.*)$', q, re.I | re.S)
    return (m.group(1).strip() if m else q.strip())


def system_prompt():
    return SYSTEM_QA


def student_text(ctx, q=""):
    """STUDENT / BASE / EVAL view. Self-contained user message (folds SYSTEM_QA in) so the training
    collator (user-only chats) and eval produce byte-identical prompts."""
    return (f"{SYSTEM_QA}\n\nPREMISES:\n{ctx}\n\nSTATEMENT: {_strip_q(q)}\n\n"
            "Reason step by step, then give your final verdict.")


def base_text(ctx, q=""):
    """BASE privilege (OPD no-gold teacher) = identical to the student view."""
    return student_text(ctx, q)


def gold_text(ctx, gold_answer, q=""):
    """GOLD privilege = teacher is shown the correct VERDICT and reasons to it as if not shown (so the
    trace is distillable to a student that never sees the answer). Arg order (ctx, gold_answer, q)
    matches kk_task.gold_text so the collator's KK-style call site is mirrored; pass q= explicitly."""
    return (f"{SYSTEM_QA}\n\nPREMISES:\n{ctx}\n\nSTATEMENT: {_strip_q(q)}\n\n"
            f"(For your private verification only — the correct verdict is: {gold_answer}.)\n\n"
            "Now reason it out yourself FROM THE PREMISES, exactly as if you had NOT been shown the "
            "answer. Your reasoning must NOT mention \"the answer\", \"the verdict\", or that you were "
            "shown anything; a reader seeing only the premises must be able to follow every step. "
            "Then give your final verdict.")


_MAP = {"true": "True", "false": "False", "unknown": "Unknown", "uncertain": "Unknown"}


def score(gen_text, gold_answer):
    """Return (correct, pred). Prefer the LAST explicit `ANSWER: <verdict>` line; fall back to the last
    standalone verdict token anywhere. Uncertain->Unknown. No solver, term-agnostic to case/markdown."""
    ms = re.findall(r"ANSWER\s*[:\-]?\s*\**\s*(True|False|Unknown|Uncertain)\b", gen_text, re.I)
    if not ms:
        ms = re.findall(r"\b(True|False|Unknown|Uncertain)\b", gen_text, re.I)
    pred = _MAP.get(ms[-1].lower()) if ms else None
    return (1 if pred == str(gold_answer) else 0), pred


def accept(gen_text, gold_answer, ctx=None):
    """Match verify.accept's return shape so gen.py/eval.py code is shared. Binary answer_correct."""
    correct, pred = score(gen_text, gold_answer)
    return {"label": "Gold" if correct else "Rejected", "pred": pred,
            "answer_correct": bool(correct), "executable": pred is not None,
            "nontrivial": True, "grounded": True}


if __name__ == "__main__":
    # self-test the scorer
    assert score("blah\nANSWER: True", "True") == (1, "True")
    assert score("... the answer is uncertain.\nANSWER: Unknown", "Unknown") == (1, "Unknown")
    assert score("ANSWER: False", "True")[0] == 0
    assert score("I think this is uncertain", "Unknown") == (1, "Unknown")  # fallback
    print("directqa scorer self-test OK")
    print("--- student_text sample ---"); print(student_text("Alice is tall.", "Is Alice tall?")[:200])
