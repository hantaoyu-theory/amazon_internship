"""Exploratory audit of missing universal rules in saved ProverQA translations."""

import argparse
from collections import Counter

from supervision import benchmark, solver

from .verdict_curve import DS, ROOT, exp, export_csv, report, solo


def shape(tree):
    """Erase one shared argument. Keep predicates, negations and connective scope."""
    if tree[0] == "pred":
        return ("pred", tree[1].lower())
    branches = tuple(map(shape, tree[1:]))
    if tree[0] in {"∧", "∨", "⊕", "↔"}:
        branches = tuple(sorted(branches))
    return (tree[0], *branches)


def index(lines):
    """Match single-variable rules to single-constant instantiations only."""
    universal, specific = {}, {}
    for i, line in enumerate(lines):
        vs, tree = solver.parse(line)
        args = {leaf[2] for leaf in solver.leaves(tree)}
        if len(args) != 1:
            continue
        (arg,) = args
        if len(arg) != 1:
            continue
        if vs and vs == arg:
            universal[shape(tree)] = i
        elif not vs and arg[0] not in ("x", "y", "z"):
            specific[shape(tree)] = i
    return universal, specific


def inspect(row, source, revised, english):
    gold = source["premises"]
    updated = revised["premises"]
    common = all(any("∀" in p for p in ref) for ref in (gold, updated))
    if not common:
        return None
    no_forall = "∀" not in row["text"]
    found = []
    if row["valid"]:
        lines, _ = benchmark.decode(row["text"])
        old, known_old = index(gold)
        new, known_new = index(updated)
        actual, specific = index(lines)
        # Discard matches if a source already contains that shape as a
        # specific fact or if the student also supplies the universal rule.
        for s in sorted(
            (old.keys() & new.keys() & specific.keys())
            - known_old.keys()
            - known_new.keys()
            - actual.keys()
        ):
            j = new[s]
            found.append((english["claims"][j], updated[j], lines[specific[s]]))
    return {
        "id": row["id"],
        "position": row["position"],
        "correct": row["correct"],
        "valid": row["valid"],
        "reading": row["reading"],
        "no_forall": int(no_forall),
        "instances": len(found),
        "english": "\n".join(x[0] for x in found),
        "reference": "\n".join(x[1] for x in found),
        "output": "\n".join(x[2] for x in found),
    }


def summarize(groups, original, revised):
    english = {
        x["id"]: x for x in exp.bank.lines(exp.bank.ROOT / "dev/alignment.jsonl")
    }
    details, totals = [], []
    for (n, k), group in sorted(groups.items()):
        counts = Counter()
        for x in group:
            uid = x["id"]
            a = inspect(x, original[uid], revised[uid], english[uid])
            if a is None:
                continue
            details.append(dict(train_n=n, verdicts=k, **a))
            counts["total"] += 1
            counts["valid"] += a["valid"]
            for flag, present in [
                ("no_forall", a["no_forall"]),
                ("instance", a["instances"] > 0),
                ("both", a["instances"] > 0 and a["no_forall"]),
            ]:
                counts[flag] += int(present)
                counts[flag + "_correct"] += int(present) * a["correct"]
                counts[flag + "_error"] += int(present and a["reading"] == "error")
        assert counts["total"] == 96
        totals.append(dict(train_n=n, verdicts=k, **counts))
    export_csv(ROOT / "scope.csv", totals)
    export_csv(ROOT / "scope_examples.csv", details)
    return {(r["train_n"], r["verdicts"], r["id"]): r for r in details}


def build(final=False):
    groups, _ = report(final=final)
    revised = {r["id"]: r for r in exp.bank.lines(exp.bank.ROOT / "dev/fol.jsonl")}
    summarize(groups, solo.sources(DS), revised)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--final", action="store_true")
    build(p.parse_args().final)
