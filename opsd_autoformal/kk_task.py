"""Knights & Knaves DIRECT-answer task module (cross-domain replication of the ProverQA privilege tables).
Self-contained: dataset generation, prompt builders (student / gold-privilege / base), and a term-agnostic
exact-match scorer. NO FOL, NO z3 — the student reads the NL puzzle and states the good/bad assignment.

Privilege analogs (parallel to ProverQA gold/base):
  base  : teacher sees only the puzzle (the dataset `question`, verbatim).           [pure capability]
  gold  : teacher sees the puzzle + the SOLUTION (good/bad assignment) and rationalizes it (STaR-style).
Locked difficulty: n_people=5, depth_constraint=4, width_constraint=3 ; budget 16384 (1.7B base ~48%).
"""
import re, json

DIFFICULTY = dict(n_people=5, depth_constraint=4, width_constraint=3)

# ---------------- dataset generation ----------------
def make_dataset(n, seed, difficulty=None):
    """Return a list of ProverQA-schema-compatible rows so the existing pipeline plumbing works unchanged:
       {id, difficulty:'kk', ctx:<full puzzle question>, q:'', gold_answer:<answer string>,
        gold_fol_premises:[], gold_fol_conclusion:'', kk_names:[...], kk_solution:[...]}"""
    import reasoning_gym as rg
    from reasoning_gym.logic.knights_knaves import KnightsKnavesConfig, KnightsKnavesDataset
    d = difficulty or DIFFICULTY
    cfg = KnightsKnavesConfig(size=n, seed=seed, **d)
    ds = KnightsKnavesDataset(cfg)
    rows = []
    for i in range(len(ds)):
        it = ds[i]; md = it["metadata"]
        rows.append({
            "id": f"kk_{seed}_{i}",
            "difficulty": "kk",
            "ctx": it["question"],          # the FULL puzzle prompt (task + puzzle + format instruction)
            "q": "",                        # unused for KK (kept for schema compat)
            "gold_answer": it["answer"],    # e.g. "Lily is an egoist, and Logan is an altruist."
            "gold_fol_premises": [],        # unused (schema compat)
            "gold_fol_conclusion": "",
            "kk_names": [str(x) for x in md["names"]],
            "kk_solution": list(md["solution"]),
        })
    return rows

# ---------------- prompts ----------------
_SYS = ("You are a careful logical reasoner. Think step by step, then give the final answer in the exact "
        "format requested at the end of the problem.")

def system_prompt():
    return _SYS

def student_text(ctx, q=""):
    """STUDENT / BASE / EVAL view: the puzzle verbatim (it already contains task + format instruction)."""
    return ctx

def gold_text(ctx, gold_answer, q=""):
    """GOLD privilege: puzzle + the solution key, teacher rationalizes it (STaR-style). Teacher must NOT
    mention that it was shown the answer — it should read as a genuine deduction (so the trace is
    distillable to a student that never sees the answer)."""
    return (ctx +
            f"\n\n[Reference solution — for your private use only: {gold_answer}]\n"
            "Work through the deduction step by step and explain how this assignment is the unique "
            "consistent one, then end with the final answer in the exact format requested above. "
            "Do NOT mention that you were given the solution; present it as your own reasoning.")

def base_text(ctx, q=""):
    """BASE privilege (OPD no-gold teacher): identical to the student view."""
    return ctx

# ---------------- scoring (term-agnostic, per-name last-mention) ----------------
def score(gen_text, gold_answer):
    """1.0 iff every (name -> role) in the gold answer matches the model's LAST-mentioned role for that
    name. Term-agnostic (angel/devil, saint/sinner, pioneer/laggard, ...). Excludes the format-instruction
    echo 'X is a angel/devil' by requiring the role token NOT be followed by '/'. Returns (correct, pred)."""
    gpairs = re.findall(r"(\w+)\s+is\s+an?\s+([a-z]+)", gold_answer.lower())
    if not gpairs:
        return 0, None
    low = gen_text.lower()
    pred = {}
    ok = 0
    for nm, role in gpairs:
        ms = re.findall(rf"{re.escape(nm)}\s+is\s+an?\s+([a-z]+)(?!\s*/)", low)
        pred[nm] = ms[-1] if ms else None
        if ms and ms[-1] == role:
            ok += 1
    return (1 if ok == len(gpairs) else 0), pred

def accept(gen_text, gold_answer, ctx=None):
    """Match the shape of verify.accept so gen/eval code can be shared. answer_correct is binary."""
    correct, pred = score(gen_text, gold_answer)
    return {"label": "Gold" if correct else "Rejected", "pred": pred,
            "answer_correct": bool(correct), "executable": True,
            "nontrivial": True, "grounded": True}


def make_split(n_train, n_test, seed=1, difficulty=None):
    """Generate ONE pool of unique puzzles and split disjointly into train/test.
    (The RG generator's `seed` reshuffles a deterministic pool, so a smaller `size` NESTS inside a larger
    one — generating train and test with different seeds/sizes LEAKS. So we make one big deduped pool and
    slice it.)"""
    d = difficulty or DIFFICULTY
    need = n_train + n_test
    rows, seen = [], set()
    over = 0
    # over-generate to cover any (rare) collisions, dedupe by question text
    while len(rows) < need and over < 20:
        batch = make_dataset(need + need // 2 + 100 * over, seed + over, d)
        for r in batch:
            if r["ctx"] not in seen:
                seen.add(r["ctx"]); rows.append(r)
        over += 1
    assert len(rows) >= need, f"only got {len(rows)} unique, need {need}"
    train = rows[:n_train]
    test = rows[n_train:n_train + n_test]
    # re-id so ids are stable/unique across the split
    for i, r in enumerate(train): r["id"] = f"kk_tr_{i}"
    for i, r in enumerate(test):  r["id"] = f"kk_te_{i}"
    return train, test


if __name__ == "__main__":
    import argparse
    from collections import Counter
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=1200)
    ap.add_argument("--n_test", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out_train", default="data/kk_train.json")
    ap.add_argument("--out_test", default="data/kk_test.json")
    a = ap.parse_args()
    train, test = make_split(a.n_train, a.n_test, a.seed)
    json.dump(train, open(a.out_train, "w"))
    json.dump(test, open(a.out_test, "w"))
    tr = set(r["ctx"] for r in train); te = set(r["ctx"] for r in test)
    print(f"train {len(train)} (uniq {len(tr)}) | test {len(test)} (uniq {len(te)}) | OVERLAP {len(tr & te)}")
    print(f"train ans-len dist: {Counter(r['gold_answer'].count(' is ') for r in train).most_common(3)}")
