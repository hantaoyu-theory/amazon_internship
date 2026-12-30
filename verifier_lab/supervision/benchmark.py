"""Separated views and common held-out scoring. Use from the verifier_lab root."""

import itertools
import json
import random
import re
import statistics
from pathlib import Path

from .fidelity import matches
from .solver import execute

ROOT = Path("data/supervision")
SETS = ("proverqa", "proofwriter", "prontoqa")
SUPPORT = 16
SCHEMA = "<predicate>(<Name>)\n¬<predicate>(<Name>)\n∀x (<predicate>(x) → <predicate>(x))\n⊢ <predicate>(<Name>)"


def rows(ds, split, key):
    if ds not in SETS:
        raise ValueError(f"Dataset outside study scope: {ds}")
    with open(ROOT / ds / split / (key + ".jsonl")) as f:
        for line in f:
            yield json.loads(line)


def sample(ds, split, seed):
    # Select one question per theory before accessing labels. Permute independently of labels.
    rng = random.Random(f"verifier-lab-v1:{seed}:{ds}:{split}")
    groups = itertools.groupby(rows(ds, split, "prompts"), key=lambda row: row["world"])
    examples = [rng.choice(list(qs)) for _, qs in groups]
    if len({x["world"] for x in examples}) != len(examples):
        raise ValueError("Repeated, noncontiguous world")
    rng.shuffle(examples)
    return examples


def render(item):
    return "\n".join(item["premises"]) + "\n⊢ " + item["conclusion"]


def decode(text):
    text = text.strip()
    block = re.fullmatch(r"```(?:fol)?\s*\n(.*?)\n```", text, re.DOTALL | re.IGNORECASE)
    if block:
        text = block[1]
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    if not 2 <= len(lines) <= 129 or not lines[-1].startswith("⊢"):
        raise ValueError("format")
    return lines[:-1], lines[-1][1:].strip()


def outcome(ds, text):
    try:
        p, q = decode(text)
    except ValueError:
        return "Invalid"
    return execute(ds, p, q)


def format_prompt(ds, row, privilege=None):
    system = "Translate every premise and the final statement into first-order logic. Output one formula per premise, in order, followed by a final line starting with ⊢ and the statement formula. No prose, proof, or verdict. Use lowercase snake_case predicates, singular nouns, third-person singular verbs, capitalized constants, and variables x, y or z. Use ¬ ∧ ∨ ⊕ → and universal rules such as ∀x ((blue(x) ∧ round(x)) → nice(x))."
    if ds.startswith("proofwriter"):
        system += " Use only signed facts, signed ground queries and one-way rules with a conjunction of signed literals as antecedent and one signed literal as consequent. Negation is explicit. Example: visits(Dog, BaldEagle)."
    if ds == "prontoqa" and not row.get("layout"):
        system += " Use the singular form of invented kinds. Example: Lempuses are wumpuses becomes ∀x (lempus(x) → wumpus(x))."
    if row.get("layout") == "schema":
        system = (
            "You are a first-order logic translator. Your entire response must be executable formulas. "
            "Translate all premises in order, one formula per line. Start the last line with ⊢ and translate "
            "only the statement on that line. No English sentences, labels, comments, or verdict. "
            "Use lowercase snake_case predicates, proper names as constants, variables x, y or z, and "
            "symbols ¬ ∧ ∨ ⊕ →. Enclose the entire body of each universal quantifier in parentheses. "
            "Do not add the statement to the premises. Here are line formats. Replace placeholders with the "
            "actual input words, omit angle brackets, and use one line for each premise.\n"
            + SCHEMA
        )
        if ds == "proofwriter":
            system += "\nUse signed ground facts, one-way rules with a conjunction of signed literals as antecedent and one signed literal as consequent, and a signed ground query. Negation is explicit. Relations use two arguments."
        if ds == "prontoqa":
            system += "\nUse singular nouns for kinds and preserve negations."
    elif row.get("layout"):
        if ds == "prontoqa":
            system += " Use the singular form of invented kinds."
        system += (
            "\nHere is the required output format, with unrelated placeholder symbols. "
            "Replace every line with the translations for this input. Use as many lines as there are premises, "
            "then translate only the final statement after ⊢. No headings, bullets or English sentences.\n"
            "quiet(Ada)\n¬loud(Bo)\n∀x (quiet(x) → calm(x))\n⊢ calm(Bo)"
        )
    body = "Premises\n" + row["context"] + "\nStatement\n" + row["statement"]
    if privilege is not None:
        body += "\n" + privilege
    if row.get("layout"):
        body += (
            "\nOutput only formulas, one per line, ending with ⊢ and the query formula."
        )
    return [{"role": "system", "content": system}, {"role": "user", "content": body}]


def dataset(ds, split, n, mode, seed=73, offset=0):
    valid = (
        "warm",
        "sft",
        "grpo",
        "opd",
        "opd_verdict",
        "opd_gold",
        "opd_both",
        "eval",
        "prompt",
    )
    if mode not in valid:
        raise ValueError(mode)
    if split != "train" and mode not in ("eval", "prompt"):
        raise ValueError("evaluation only")
    xs = sample(ds, split, seed if split == "train" else 1001)[offset : offset + n]
    if len(xs) != n:
        raise ValueError("budget too large")
    for x in xs:
        x["dataset"] = ds
    lookup = {x["id"]: x for x in xs}
    if mode in ("warm", "sft", "opd_gold", "opd_both"):
        for lab in rows(ds, split, "fol"):
            if lab["id"] in lookup:
                lookup[lab["id"]]["reference"] = render(lab)
    if mode in ("grpo", "opd_verdict", "opd_both", "eval"):
        for lab in rows(ds, split, "verdicts"):
            if lab["id"] in lookup:
                lookup[lab["id"]]["y"] = lab["verdict"]
    return xs


def diagnostics(results, split):
    # Join evaluation references only after all generations are complete.
    for ds in SETS:
        selected = {x["id"]: x for x in results if x["dataset"] == ds}
        for ref in rows(ds, split, "fol"):
            if ref["id"] in selected:
                r = selected[ref["id"]]
                r["structure"] = r["prediction"] in (
                    "True",
                    "False",
                    "Unknown",
                ) and matches(r["text"], ref)
    return metrics(results)


def metrics(rows):
    # One greedy sample per question. Any parsing failure or inconsistency receives zero.
    results = {}
    for ds in SETS:
        g = [r for r in rows if r["dataset"] == ds]
        assert len(g) == len({r["id"] for r in g}) and g
        results[ds] = {
            "n": len(g),
            "accuracy": statistics.mean(r["prediction"] == r["y"] for r in g),
            "valid": statistics.mean(
                r["prediction"] in ("True", "False", "Unknown") for r in g
            ),
            "by_class": {
                v: statistics.mean(r["prediction"] == v for r in g if r["y"] == v)
                for v in sorted({r["y"] for r in g})
            },
        }
        results[ds]["balanced_accuracy"] = statistics.mean(
            results[ds]["by_class"].values()
        )
        if "structure" in g[0]:
            results[ds]["structure"] = statistics.mean(r["structure"] for r in g)
    if "structure" in rows[0]:
        results["macro_structure"] = statistics.mean(
            results[d]["structure"] for d in SETS
        )
    results["macro_accuracy"] = statistics.mean(results[d]["accuracy"] for d in SETS)
    return results


if __name__ == "__main__":
    tests = []
    for d in SETS:
        for seed in (73, 137, 293):
            examples = sample(d, "train", seed)
            assert len(examples) >= SUPPORT + 1024
            assert len({x["context"] for x in examples}) == len(examples)
        # Replay 300 held-out references through the same parser and evaluator that see model outputs.
        ref = {x["id"]: render(x) for x in rows(d, "test", "fol")}
        for x in dataset(d, "test", 300, "eval"):
            tests.append(
                dict(**x, text=ref[x["id"]], prediction=outcome(d, ref[x["id"]]))
            )
        for a in ["sft", "opd", "grpo", "opd_gold", "opd_verdict"]:
            r = dataset(d, "train", 32, a, 73, SUPPORT)
            assert all(
                ("reference" in x) == (a in ["sft", "opd_gold"])
                and ("y" in x) == (a in ["grpo", "opd_verdict"])
                for x in r
            )
        assert outcome(d, "broken") == "Invalid"
    scores = diagnostics(tests, "test")
    assert scores["macro_accuracy"] == scores["macro_structure"] == 1
    path = Path("supervision/test_ids.json")
    ids = [x["id"] for x in tests]
    if path.exists():
        assert json.loads(path.read_text()) == ids
    else:
        path.write_text(json.dumps(ids, indent=1))
    print(metrics(tests))
