"""
Verification / reward for NL->FOL autoformalization on ProverQA, Sequent-Prover style.

The model emits a FOL formalization (premises + a conclusion). We:
  1. EXTRACT the FOL premises + conclusion from the model's text,
  2. convert FOL->SMT (fol_to_smt) and run z3 dual-solve -> verdict (True/False/Unknown),
  3. ACCEPT predicate (Sequent-Prover): answer-correct AND executable AND non-trivial AND grounded.

verdict_of(text)            -> (pred, detail)            : run the model's FOL through z3
accept(text, gold_answer, ctx) -> dict {label, ...}      : Gold / Silver / Rejected

Curation labels (Sequent-Prover):
  Gold     = answer-correct AND executable AND non-trivial AND grounded
  Silver   = answer-correct but fails a quality check (trivial/ungrounded)
  Rejected = wrong answer OR not executable
"""
import re
from fol_to_smt import fol_to_smt
from rlvr_study import verdict

# ---------- extract FOL from model output ----------
# Model is asked to emit a ```fol ... ``` block: premise lines then a `⊢ conclusion` (or
# `CONCLUSION:`) line. We tolerate several markers.
_BLOCK = re.compile(r"```(?:fol|lean|logic)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
# brace-delimited variant: ```fol { ... } ``` (thinking models sometimes wrap the block in braces).
# Captures the inside of the outermost {...}; tried only if the canonical newline form doesn't match.
_BLOCK_BRACE = re.compile(r"```(?:fol|lean|logic)?\s*\{(.*)\}\s*```", re.DOTALL | re.IGNORECASE)
_CONCL_MARK = re.compile(r"^\s*(?:⊢|\\vdash|CONCLUSION:|Conclusion:|conclusion:|GOAL:|⊨)\s*(.*)$")


def extract_fol(text):
    """Return (premise_fols:list, conclusion_fol:str) or (None, None)."""
    # Strip the model's thinking block so extraction targets the post-reasoning answer. Handle both
    # Qwen3 (</think>) and Gemma-4 (<|channel>thought…<channel|> or open-only <|think|>) delimiters;
    # falls back to the whole text if no close tag is present (the ```fol``` fallback still fires).
    if "</think>" in text:
        ans = text.split("</think>", 1)[1]
    elif "<channel|>" in text:
        ans = text.split("<channel|>", 1)[1]            # Gemma-4 closes its thought channel here
    elif "<|think|>" in text:
        ans = text.rsplit("<|think|>", 1)[1]            # open-only Gemma-4 thinking marker
    else:
        ans = text
    m = _BLOCK.search(ans) or _BLOCK.search(text)
    if m is None:
        # canonical newline form absent -> try brace-delimited ```fol { ... } ```
        m = _BLOCK_BRACE.search(ans) or _BLOCK_BRACE.search(text)
    body = m.group(1).strip() if m else None
    if body is None:
        # fallback: look for a region with FOL-ish lines containing ⊢. Search `ans` first, then the
        # WHOLE text (some reasoning models — Phi-4-mini, R1-distill — write bare FOL lines INSIDE the
        # <think> block with no ```fence, so the post-think `ans` is empty; the whole-text scan recovers it).
        if "⊢" in ans:
            body = ans
        elif "⊢" in text:
            body = text
        else:
            return None, None
    lines = [ln.strip() for ln in body.splitlines() if ln.strip() and not ln.strip().startswith(";")]
    # STRIP line-labels some models prepend (Phi-4/R1: "premise1:", "P3:", "1.", "- ", "Premise 2 -")
    # BEFORE the line is treated as FOL — these prefixes are not part of the formula and break the tokenizer
    # (e.g. `expected ')' got 'or'` from "premise1: (A ∨ B)"). Only strips a leading label token; a genuine
    # FOL line like "∀x (P(x) → Q(x))" has no such prefix so is untouched (additive; Qwen/Gemma unaffected).
    _LABEL = re.compile(r"^\s*(?:premise|prem|p|hypothesis|hyp|axiom|formula|fact|statement)\s*\d*\s*[:.\-)]\s*", re.IGNORECASE)
    _NUMBERED = re.compile(r"^\s*(?:\(?\d+[.\):]|[-*•])\s+")
    def _delabel(ln):
        ln2 = _LABEL.sub("", ln)
        if ln2 is ln or ln2 == ln:
            ln2 = _NUMBERED.sub("", ln)
        return ln2.strip()
    lines = [_delabel(ln) for ln in lines]
    lines = [ln for ln in lines if ln]
    # drop stray fence/brace artifacts harvested when a non-canonical block format slips into `body`
    # (e.g. raw-text fallback grabbing "```fol {" or a lone "}"); never valid FOL lines.
    lines = [ln for ln in lines if ln not in ("{", "}") and not re.match(r"```", ln)
             and not re.fullmatch(r"(?:fol|lean|logic)?\s*[\{\}]?", ln, re.IGNORECASE)]
    premises, concl = [], None
    for ln in lines:
        cm = _CONCL_MARK.match(ln)
        if cm:
            concl = cm.group(1).strip()
        else:
            premises.append(ln)
    if concl is None and premises:
        # if no explicit marker, treat the LAST line as the conclusion
        concl = premises.pop()
    if not concl:
        return None, None
    return premises, concl


def verdict_of(text, z3_timeout=5.0):
    """Run the model's FOL through fol_to_smt -> z3 dual-solve. Returns (pred, detail)."""
    prem, concl = extract_fol(text)
    if not concl:
        return None, {"err": "no_fol_extracted"}
    try:
        th, c = fol_to_smt(prem, concl)
    except Exception as e:
        return None, {"err": f"fol2smt:{type(e).__name__}:{str(e)[:80]}"}
    try:
        pred, detail = verdict(th, c, z3_timeout, tolerant=True)
    except Exception as e:
        return None, {"err": f"z3:{type(e).__name__}"}
    detail = dict(detail or {}); detail["n_premises"] = len(prem)
    return pred, detail


# ---------- quality checks (Sequent-Prover non-triviality + grounding) ----------
_STOP = {"the", "is", "are", "a", "an", "of", "to", "in", "and", "or", "not", "based",
         "above", "information", "following", "statement", "true", "false", "uncertain",
         "who", "that", "this", "either", "both", "if", "then", "all", "any", "anyone",
         "someone", "no", "every", "some", "will", "be", "has", "have"}


def _entities(ctx):
    words = re.findall(r"[A-Za-z][A-Za-z_]{2,}", ctx.lower())
    return {w for w in words if w not in _STOP}


def _grounding(prem, concl, ctx, thresh=0.20):
    """Fraction of context content-words that appear (as substrings) in the FOL. Sequent uses
    a permissive substring measure with threshold ~0.25; we use 0.20."""
    ents = _entities(ctx)
    if not ents:
        return True
    fol_lc = (" ".join(prem) + " " + (concl or "")).lower()
    hit = sum(1 for e in ents if e[:6] in fol_lc)  # prefix match to tolerate snake_case fusion
    return (hit / len(ents)) >= thresh


def _non_trivial(prem, concl):
    """Reject degenerate formalizations: need >=1 premise + a conclusion, conclusion not a bare
    literal tautology, at least one predicate symbol present."""
    if not prem or not concl:
        return False
    blob = " ".join(prem) + " " + concl
    if not re.search(r"[a-zA-Z_]+\s*\(", blob):   # has a predicate application
        # propositional atoms (no parens) are still OK if there are named atoms
        if not re.search(r"[a-z_]{3,}", blob):
            return False
    if concl.strip() in ("True", "true", "False", "false", "⊤", "⊥"):
        return False
    return True


def accept(text, gold_answer, ctx, z3_timeout=5.0):
    """Sequent-Prover acceptance predicate -> Gold / Silver / Rejected."""
    prem, concl = extract_fol(text)
    pred, detail = verdict_of(text, z3_timeout)
    executable = pred is not None
    answer_correct = (pred == gold_answer)
    nontrivial = _non_trivial(prem or [], concl or "")
    grounded = _grounding(prem or [], concl or "", ctx)
    if not executable or not answer_correct:
        label = "Rejected"
    elif nontrivial and grounded:
        label = "Gold"
    else:
        label = "Silver"
    return {"label": label, "pred": pred, "answer_correct": answer_correct,
            "executable": executable, "nontrivial": nontrivial, "grounded": grounded,
            "n_premises": len(prem or []), "detail": detail}
