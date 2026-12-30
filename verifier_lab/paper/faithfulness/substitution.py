"""Join greedy generations, solver answers and direct English review for ProverQA."""

import itertools
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from supervision import benchmark, solver
from supervision import substitution as lab

from . import solo
from . import substitution_read as sr
from . import verdict_curve as prior
from .binary import export_csv
from .substitution_paths import FIXED, ROOT, folder

DS = "proverqa"
NOTES = Path(__file__).with_suffix(".tsv")
DEV = Path("data/proverqa_expanded_v1/dev")
GRADES = {"F": "faithful", "Q": "qualified", "E": "error"}
read, save, sha, lines, ids = lab.read, lab.save, lab.sha, lab.lines, lab.ids
key = solo.key


def history():
    prev, _ = prior.known()
    for r in solo.checks.sheet(prior.ROOT / "translations.csv"):
        assert r["reading"] in GRADES.values()
        assert solo.checks.sha(r["text"].encode()) == r["text_sha256"]
        prev[key(r)] = r
    if FIXED and (lab.ROOT / "translations.csv").is_file():
        # A judgment may be reused for the exact same question and output.
        # No model, score, or training cost from the old grid is imported here.
        for r in solo.checks.sheet(lab.ROOT / "translations.csv"):
            if r["reading"] in GRADES.values():
                assert solo.checks.sha(r["text"].encode()) == r["text_sha256"]
                prev[key(r)] = r
    return prev


def explain_invalid(text):
    try:
        ps, q = benchmark.decode(text)
        for j, clause in enumerate(ps + [q]):
            try:
                solver.parse(clause)
            except ValueError as e:
                return f"Cannot parse {'the query' if j == len(ps) else 'P' + str(j + 1)} ({e})."
        solver.solve(ps, [q])
    except (ValueError, TypeError, IndexError, RecursionError) as e:
        return f"Invalid translation ({e})."
    raise AssertionError(text)


def get_rows():
    src = solo.sources(DS)
    sensitive = {
        r["id"]: int(r["prediction"] == src[r["id"]]["verdict"])
        for r in lines(DEV / "audit.jsonl")
    }
    dev = lab.digest(lab.pilot.dev())
    assert sum(sensitive.values()) == 140
    for seed in lab.SEEDS:
        for n in lab.GOLD:
            root = folder(seed, n).parent
            for ep in sorted(
                root.glob("*/evaluation.json"),
                key=lambda x: (
                    x.parent.name == "repeat",
                    len(x.parent.name),
                    x.parent.name,
                ),
            ):
                path = ep.parent
                stats = read(path / "done.json")
                recipe = read(path / "recipe.json")
                assert read(ep) == {
                    "outputs": sha(path / "dev.jsonl"),
                    "dev": dev,
                    "adapter": stats["adapter"],
                }
                assert recipe["n"] == n and recipe["seed"] == seed
                rows = lines(path / "dev.jsonl")
                assert ids(rows) == list(src)
                for i, r in enumerate(rows, 1):
                    x = src[r["id"]]
                    pred = r["prediction"]
                    assert pred == benchmark.outcome(DS, r["text"])
                    yield {
                        "seed": seed,
                        "m": n,
                        "arm": path.name,
                        "x": recipe.get("unique", 0),
                        "visits": 0 if path.name == "sft" else recipe["visits"],
                        "position": i,
                        "id": r["id"],
                        "aligned": sensitive[r["id"]],
                        "context": x["context"],
                        "statement": x["statement"],
                        "verdict": x["verdict"],
                        "prediction": pred,
                        "correct": int(pred == x["verdict"]),
                        "tokens": r["tokens"],
                        "text_sha256": solo.checks.sha(r["text"].encode()),
                        "text": r["text"],
                    }


@lru_cache(maxsize=50000)
def syntax(text):
    ps, q = benchmark.decode(text)
    return tuple(sorted(map(solver.parse, ps))), solver.parse(q)


def annotate(rows):
    prev = history()
    ratings = {key(r): r for r in solo.checks.sheet(NOTES)} if NOTES.exists() else {}
    errors = sr.known_errors()
    by_form = defaultdict(list)
    data = {key(r): r for r in rows}
    for r in itertools.chain(
        prev.values(), (data[k] | v for k, v in ratings.items() if k in data)
    ):
        if r["prediction"] != "Invalid" and r["id"] in solo.sources(DS):
            by_form[r["id"], sr.normal(r["text"])].append(r)
    todo = {}
    for k, r in data.items():
        if k in ratings:
            a = ratings[k]
            method = "direct"
        elif k in prev:
            a = prev[k]
            assert all(r[f] == a[f] for f in ("context", "statement", "text"))
            method = "previous"
        elif r["prediction"] == "Invalid":
            a = {"reading": "error", "reading_note": explain_invalid(r["text"])}
            method = "parse"
        else:
            prior_rows = by_form[r["id"], sr.normal(r["text"])]
            if len({z["reading"] for z in prior_rows}) == 1:
                a = prior_rows[0]
                method = "parsed"
            elif evidence := sr.witness(r, errors):
                a = {"reading": "error", "reading_note": evidence}
                method = "clause"
            elif FIXED and (evidence := sr.missing_universal(r)):
                a = {"reading": "error", "reading_note": evidence}
                method = "scope"
            else:
                a = {"reading": "pending", "reading_note": ""}
                method = "pending"
                todo[k] = r
        r.update(reading=a["reading"], reading_note=a["reading_note"], method=method)
    for r in rows:
        z = data[key(r)]
        r.update(
            reading=z["reading"], reading_note=z["reading_note"], method=z["method"]
        )
    return todo


def process():
    rows = list(get_rows())
    todo = annotate(rows)
    print(
        len(rows),
        "rows",
        len(set(map(key, rows))),
        "unique",
        Counter(r["method"] for r in rows),
    )
    export_csv(ROOT / "translations.csv", rows)
    pending = sorted(todo.values(), key=lambda r: (r["position"], r["text_sha256"]))
    save(ROOT / "pending.json", pending)
    for k, g in itertools.groupby(rows, key=lambda r: (r["seed"], r["m"], r["arm"])):
        group = list(g)
        counts = Counter(r["reading"] for r in group)
        print(
            *k,
            sum(r["correct"] for r in group),
            *(counts[v] for v in ["faithful", "qualified", "error", "pending"]),
        )


if __name__ == "__main__":
    process()
