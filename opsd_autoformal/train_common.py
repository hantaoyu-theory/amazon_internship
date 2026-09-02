"""
Shared training utilities for the ProverQA OPSD/SFT/DPO comparison.

Defines the student prompt (NL-only, identical across all 3 methods + eval) and helpers to
build training datasets from the curated trajectory JSONL files (results/traj_*.jsonl).

Student prompt convention (MUST match gen.py's base prompt and eval.py exactly):
  system: SYSTEM ; user: USER(ctx, q) ; assistant: <model's reasoning + ```fol``` block>
"""
import json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "core"))

SYSTEM = (
    "You translate a natural-language logical-reasoning problem into a first-order logic (FOL) "
    "formalization. You are given PREMISES (context) and a STATEMENT (the question's claim). "
    "Produce FOL for each premise and for the statement.\n"
    "Think step by step about the predicates, entities, quantifiers, and connectives, then output "
    "ONE ```fol ... ``` block: one FOL formula per premise (one per line), then a final line "
    "`⊢ <conclusion-FOL>` giving the FOL of the STATEMENT.\n"
    "Use standard FOL syntax: ∀ ∃ ∧ ∨ ¬ → ↔ ⊕ , predicates like likes(Alice, Bob), constants "
    "capitalized. Do NOT decide whether the statement is true — a solver does that. Just translate "
    "faithfully."
)


import re as _re
def _strip_q(q):
    """BARE-STATEMENT variant (env-gated BARE_STMT=1): drop ProverQA's 'is the following statement
    true, false, or uncertain?' preamble so STATEMENT-to-formalize gets the bare claim. This removes
    the ORIGINAL prompt's only contradiction (SYSTEM says 'do NOT decide truth' while q asks 'is it
    true/false/uncertain?') WITHOUT touching the SYSTEM guardrail. Default OFF = byte-identical canonical."""
    if os.environ.get("BARE_STMT") != "1":
        return q
    m = _re.search(r'true,?\s*false,?\s*or uncertain\?\s*(.*)$', q, _re.I | _re.S)
    return (m.group(1).strip() if m else q.strip())


def user_msg(ctx, q):
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            "Produce the FOL formalization (premise formulas, then `⊢ conclusion`).")


def teacher_msg(ctx, q, gold_premises, gold_conclusion):
    """Privileged teacher prompt (sees gold FOL) — only used by OPSD's teacher forward pass."""
    gold = "\n".join(gold_premises) + f"\n⊢ {gold_conclusion}"
    return (f"PREMISES:\n{ctx}\n\nSTATEMENT to formalize: {_strip_q(q)}\n\n"
            f"(For your private verification only — a known-correct FOL formalization is:\n"
            f"```fol\n{gold}\n```\n)\n\n"
            "Now FORMALIZE the problem yourself. Write your reasoning as a genuine derivation FROM "
            "THE NATURAL LANGUAGE: identify entities, predicates, quantifiers, connectives — exactly "
            "as if you had NOT been shown the answer. Your reasoning must NOT mention 'the reference', "
            "'the answer', or that you were shown anything; a reader seeing only the NL must be able "
            "to follow every step. Then output the final ```fol``` block.")


def load_traj(path):
    return [json.loads(l) for l in open(path)]


def gold_completion(rec):
    """The assistant completion to imitate: the trajectory's full_text (reasoning + fol block).
    For SFT we use the PRIVILEGED teacher's Gold trajectories, but the assistant text must be the
    student-shaped output (no privilege leak). gen.py's v1 prompt already forbids mentioning the
    reference, so full_text reads as a clean derivation. We use it directly."""
    return rec["full_text"]


def build_sft_dataset(traj_path, tokenizer, gold_only=True):
    """Build a TRL-style text dataset from Gold trajectories. Each example is the student
    (system,user,assistant) chat rendered to one `text` field."""
    from datasets import Dataset
    rows = load_traj(traj_path)
    if gold_only:
        rows = [r for r in rows if r["label"] == "Gold"]
    texts = []
    for r in rows:
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_msg(r["ctx"], r["q"])},
            {"role": "assistant", "content": gold_completion(r)},
        ]
        texts.append(tokenizer.apply_chat_template(messages, tokenize=False))
    return Dataset.from_dict({"text": texts})


def build_dpo_dataset(base_path, priv_path, tokenizer, chosen_from_priv_only=False):
    """DPO pairs: chosen = a GOLD trajectory, rejected = a Rejected/Silver trajectory for the SAME
    problem id. Prefer base's own rejected (on-policy negatives); chosen from priv Gold if base has
    no Gold for that id (Sequent-Prover style: Gold vs {Silver,Rejected}).
    chosen_from_priv_only=True (DPO-from-+1 control): chosen is ALWAYS the priv-path's Gold (the +1
    author's reasoning), NEVER the student's own Gold — so the ONLY thing that changes vs from-self DPO
    is the author of the positive. rejected stays the student's own Rejected/Silver rollout."""
    from datasets import Dataset
    # KEY on (ctx, q): ProverQA `id` is NOT unique (1200 records, only 495 ids, max dup=3 with
    # distinct ctx/q). id-keying paired ~65% of chosen-Gold with a REJECTED from a DIFFERENT problem
    # (off-design: Sequent-Prover wants Gold vs THIS problem's own wrong answer). Composite key fixes it.
    def _k(r):
        return (r["ctx"], r["q"])
    base = {}
    for r in load_traj(base_path):
        base.setdefault(_k(r), []).append(r)
    priv = {}
    for r in load_traj(priv_path):
        priv.setdefault(_k(r), []).append(r)
    prompts, chosen, rejected = [], [], []
    for pid, brecs in base.items():
        rejs = [r for r in brecs if r["label"] in ("Rejected", "Silver")]
        if not rejs:
            continue
        # chosen: a Gold for this problem — same (ctx,q). Default: base's own Gold preferred, else priv's.
        # DPO-from-+1: chosen ALWAYS from priv (the +1 author's Gold), ignoring the student's own Gold.
        if chosen_from_priv_only:
            golds = [r for r in priv.get(pid, []) if r["label"] == "Gold"]
        else:
            golds = [r for r in brecs if r["label"] == "Gold"] or \
                    [r for r in priv.get(pid, []) if r["label"] == "Gold"]
        if not golds:
            continue
        g, b = golds[0], rejs[0]
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM},
             {"role": "user", "content": user_msg(g["ctx"], g["q"])}],
            tokenize=False, add_generation_prompt=True)
        prompts.append(prompt)
        chosen.append(gold_completion(g))
        rejected.append(gold_completion(b))
    return Dataset.from_dict({"prompt": prompts, "chosen": chosen, "rejected": rejected})


if __name__ == "__main__":
    # quick stats without loading a tokenizer
    base = load_traj("results/traj_base.jsonl")
    priv = load_traj("results/traj_priv.jsonl")
    import collections
    print("base labels:", dict(collections.Counter(r["label"] for r in base)))
    print("priv labels:", dict(collections.Counter(r["label"] for r in priv)))
    # how many DPO pairs are constructible?
    base_by = collections.defaultdict(list)
    for r in base: base_by[r["id"]].append(r)
    priv_by = collections.defaultdict(list)
    for r in priv: priv_by[r["id"]].append(r)
    npairs = 0
    for pid, brecs in base_by.items():
        rejs = [r for r in brecs if r["label"] in ("Rejected", "Silver")]
        golds = [r for r in brecs if r["label"] == "Gold"] or [r for r in priv_by.get(pid, []) if r["label"] == "Gold"]
        if rejs and golds: npairs += 1
    print(f"constructible DPO pairs: {npairs}")
    print(f"SFT Gold examples (priv): {sum(1 for r in priv if r['label']=='Gold')}")
