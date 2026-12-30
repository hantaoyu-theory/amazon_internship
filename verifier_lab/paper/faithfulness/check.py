"""Offline review of the two fixed SFT development outputs. No test data or training.

Run from the repository root with python -m paper.faithfulness.check.
"""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import z3

from supervision.benchmark import SETS, dataset, decode, outcome, render, rows
from supervision.equivalence import equivalent, formula
from supervision.fidelity import matches
from supervision.solver import leaves, parse, proofwriter

from .controlled import from_english

ROOT = Path(__file__).resolve().parent
RUN = Path("runs/flops/s73")
DIGEST = {
    192: "197bfcb7bc5d632f0a33cf1a23698752d1b1ecbe88897525d9c12ed1b6d7dc87",
    768: "2751a1464fd67b02bd697f21c443c9db91fc16a626266a201d857bf8513f4339",
}
REVIEW = json.loads((ROOT / "review.json").read_text())
ENGLISH_DIGEST = "7d9c5ec7ff01212f57d29868f15ae79187e15bb0d2e7489f414226829837c288"


def readings(sources):
    """Load the separate direct reading of every saved translation, keyed by ID."""
    prompts = {k: [v["context"], v["statement"]] for k, v in sources.items()}
    encoded = json.dumps(prompts, sort_keys=True, ensure_ascii=False).encode()
    if hashlib.sha256(encoded).hexdigest() != ENGLISH_DIGEST:
        raise ValueError("The reviewed English prompts changed.")
    result = {}
    with (ROOT / "direct.tsv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            key = (int(row.pop("training")), row.pop("id"))
            if (
                key in result
                or row["reading"] not in {"faithful", "qualified", "error"}
                or row["query_reading"] not in {"faithful", "error"}
                or (row["query_reading"] == "error" and row["reading"] != "error")
                or not row["reading_note"].strip()
            ):
                raise ValueError(f"Invalid direct review for {key}")
            result[key] = row
    if set(result) != {(n, k) for n in DIGEST for k in sources}:
        raise ValueError("Expected one direct review per checkpoint and prompt.")
    return result


def active_names(formulas, choices):
    predicates, constants = set(), set()
    for text in formulas:
        bound, ast = parse(text)
        for _, p, args in leaves(ast):
            predicates.add(p)
            constants.update(a for a in args if a not in bound)
    # Use a single mapping for all the premises and the query of this example.
    # A split symbol must stay split, even if the intended synonym looks obvious.
    for names in (predicates, constants):
        assert len({choices.get(x, x) for x in names}) == len(names), names
    return {k: v for k, v in choices.items() if k in predicates | constants}


def compare(ds, gold, generated, choices):
    # ProofWriter rules are directional with explicit negative facts.
    # Keep their signed syntax and fixed English vocabulary intact.
    if ds != "proverqa":
        left = list(map(parse, gold))
        right = list(map(parse, generated))
        eq = lambda a, b: a == b
        names = {}
    else:
        names = active_names(generated, choices)
        left = [formula(f, {}) for f in gold]
        right = [formula(f, names) for f in generated]
        eq = equivalent
    eqlen = len(left) == len(right)
    different = (
        [i for i, (a, b) in enumerate(zip(left[:-1], right[:-1]), 1) if not eq(a, b)]
        if eqlen
        else None
    )
    query_ok = eq(left[-1], right[-1])
    per_line = eqlen and not different and query_ok
    # Extra diagnostic only. Never use other premises to excuse a bad line.
    whole = None
    if ds == "proverqa":
        whole = per_line or (
            query_ok and equivalent(z3.And(*left[:-1]), z3.And(*right[:-1]))
        )
    return {
        "alias_map": names,
        "different_premises": different,
        "query_ok": query_ok,
        "line_equivalent": per_line,
        "theory_equivalent": whole,
    }


def source_views():
    sources = {}
    for ds in SETS:
        items = dataset(ds, "dev", 32, "prompt")
        refs = {r["id"]: r for r in rows(ds, "dev", "fol")}
        labels = {r["id"]: r["verdict"] for r in rows(ds, "dev", "verdicts")}
        for item in items:
            k = item["id"]
            ref = refs[k]
            if ds != "proverqa":
                reconstructed = from_english(ds, item)
                assert list(map(parse, reconstructed)) == list(
                    map(parse, [*ref["premises"], ref["conclusion"]])
                ), k
            sources[k] = dict(**item, ref=ref, verdict=labels[k])
    assert len(sources) == 96
    return sources


def review(n, sources):
    path = RUN / f"n{n // 3}/sft"
    raw = (path / "dev.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST[n]:
        raise ValueError(
            "These annotations only apply to the reviewed development generations."
        )
    structure = json.loads((path / "dev.structure.json").read_text())
    direct = readings(sources)
    out = []
    for line in raw.decode().splitlines():
        x = json.loads(line)
        k = x["id"]
        ds = x["dataset"]
        src = sources[k]
        ref = src["ref"]
        assert x["y"] == src["verdict"] and ds == src["dataset"]
        assert outcome(ds, x["text"]) == x["prediction"]
        assert matches(x["text"], ref) == structure[k]
        annotation = REVIEW.get(k, {})
        audit = annotation.get(str(n), {"review": "agree", "note": ""})
        p, q = decode(x["text"])
        gold = [*ref["premises"], ref["conclusion"]]
        comp = compare(ds, gold, [*p, q], annotation.get("names", {}))
        if comp["line_equivalent"] != (audit["review"] == "agree"):
            raise ValueError((n, k, comp, audit))
        if audit["review"] == "combined":
            assert comp["theory_equivalent"]
        assert not comp["line_equivalent"] or x["prediction"] == x["y"]
        exact = x["text"] == render(ref)
        category = audit["review"]
        if category == "agree":
            category = "literal" if exact else "renamed" if structure[k] else "rewrite"
        out.append(
            dict(
                training=n,
                **x,
                correct=x["prediction"] == x["y"],
                structure=structure[k],
                category=category,
                note=audit["note"],
                **direct[n, k],
                **comp,
            )
        )
    assert {r["id"] for r in out} == set(sources) and len(out) == len(sources)
    return out


def reuse_pw(items, sources):
    """Replay separately supplied questions on the original generated premises."""
    worlds = defaultdict(list)
    for x in rows("proofwriter", "dev", "fol"):
        worlds[x["id"].rsplit(":", 1)[0]].append(x)
    ys = {x["id"]: x["verdict"] for x in rows("proofwriter", "dev", "verdicts")}
    prompts = {x["id"]: x["statement"] for x in rows("proofwriter", "dev", "prompts")}
    checks = []
    for x in items:
        if x["dataset"] != "proofwriter":
            continue
        src = sources[x["id"]]
        ref = src["ref"]
        other = [
            r
            for r in worlds[src["world"]]
            if r["conclusion"].lstrip("¬") != ref["conclusion"].lstrip("¬")
        ]
        questions = [y["conclusion"] for y in other]
        assert proofwriter(ref["premises"], questions) == [ys[y["id"]] for y in other]
        results = proofwriter(decode(x["text"])[0], questions)
        for y, v in zip(other, results, strict=True):
            k = y["id"]
            checks.append(
                {
                    "training": x["training"],
                    "original": x["id"],
                    "id": k,
                    "english": prompts[k],
                    "query": y["conclusion"],
                    "gold": ys[k],
                    "prediction": v,
                }
            )
    return checks


def run():
    src = source_views()
    out = []
    followups = []
    for n in (768, 192):
        records = review(n, src)
        out.extend(records)
        for ds in [*SETS, "all"]:
            subset = [x for x in records if ds == "all" or x["dataset"] == ds]
            print(
                n,
                ds,
                len(subset),
                {
                    k: sum(x[k] for x in subset)
                    for k in ["correct", "structure", "line_equivalent"]
                },
                Counter(x["category"] for x in subset),
                "English review",
                Counter(x["reading"] for x in subset),
                "among correct verdicts",
                Counter(x["reading"] for x in subset if x["correct"]),
            )
        checks = reuse_pw(records, src)
        followups.extend(checks)
        print(
            n,
            len(checks),
            "additional ProofWriter queries. Disagreements:",
            [x for x in checks if x["prediction"] != x["gold"]],
        )
    return src, out, followups


if __name__ == "__main__":
    run()
