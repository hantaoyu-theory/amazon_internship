"""Review intermediate outputs on the main grid and the separate seed-293 repeat."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from supervision import substitution as ex
from supervision.substitution_fixed_sft import GRID, ROOT, folder

from . import substitution as review
from .binary import export_csv
from .substitution_paths import FIXED

N = 150
sheet = review.solo.checks.sheet


def bank(seed=73):
    assert FIXED and seed in (73, 293)
    name = "stages" if seed == 73 else "quarters"
    src = review.solo.sources(review.DS)
    dev = ex.digest(ex.pilot.dev())
    assert len(src) == N
    old = defaultdict(list)
    for r in sheet(ROOT / "translations.csv"):
        if int(r["seed"]) == seed and int(r["x"]) in (0, *GRID):
            old[folder(seed, int(r["m"]), r["arm"])].append(r)
    if seed == 73:
        for r in sheet(ROOT / "half_translations.csv"):
            old[folder(73, int(r["m"]), r["arm"]) / "half"].append(r)
        assert len(old) == 26
    points = [
        r
        for r in sheet(ROOT / "accuracy_points.csv")
        if int(r["seed"]) == seed and int(r["x"]) in (0, *GRID)
    ]
    if seed == 73:
        assert len(points) == 63
    else:
        assert 4 <= len(old) <= 9 and len(points) == 5 * len(old)
    docs = {}
    for p in points:
        path = Path(p["path"])
        if path in docs:
            continue
        assert ex.read(path / "evaluation.json") == {
            "outputs": ex.sha(path / "dev.jsonl"),
            "adapter": p["adapter"],
            "dev": dev,
        }
        assert p["adapter"] == ex.sha(path / ex.AD)
        rows = ex.lines(path / "dev.jsonl")
        assert ex.ids(rows) == list(src)
        group = []
        for i, r in enumerate(rows, 1):
            uid = r["id"]
            x = src[uid]
            q = {
                "path": str(path),
                "position": i,
                "id": uid,
                "context": x["context"],
                "statement": x["statement"],
                "verdict": x["verdict"],
                "text": r["text"],
                "text_sha256": review.solo.checks.sha(r["text"].encode()),
                "prediction": r["prediction"],
                "correct": int(r["prediction"] == x["verdict"]),
            }
            if path in old:
                a = old[path][i - 1]
                assert all(
                    a[f] == q[f]
                    for f in ("text", "id", "verdict", "prediction", "text_sha256")
                )
                assert a["reading"] in review.GRADES.values()
                q.update({k: a[k] for k in ("reading", "reading_note", "method")})
            group.append(q)
        docs[path] = group
    assert len(docs) == (43 if seed == 73 else 4 * len(old) + 1)
    assert set(old) <= set(docs)
    fresh = [r for path, rows in docs.items() if path not in old for r in rows]
    prior = {review.key(r): r for path in old for r in docs[path]}
    if seed == 293:
        for a in sheet(ROOT / "stages_translations.csv"):
            assert a["reading"] in review.GRADES.values()
            k = review.key(a)
            if k in prior:
                assert a["reading"] == prior[k]["reading"]
            prior[k] = a
    known_form = defaultdict(list)
    sr = review.sr
    for r in prior.values():
        if r["prediction"] != "Invalid":
            known_form[r["id"], sr.normal(r["text"])].append(r)
    review.annotate(fresh)
    todo = {}
    for r in fresh:
        k = review.key(r)
        if k in prior:
            a = prior[k]
            assert (a["id"], a["text"]) == (r["id"], r["text"])
            r.update(
                reading=a["reading"], reading_note=a["reading_note"], method="previous"
            )
        if r["reading"] == "pending":
            matches = known_form[r["id"], sr.normal(r["text"])]
            if len({t["reading"] for t in matches}) == 1:
                a = matches[0]
                r.update(
                    reading=a["reading"],
                    reading_note=a["reading_note"],
                    method="parsed",
                )
            else:
                todo[k] = r
    ex.save(
        ROOT / f"{name}_pending.json",
        sorted(todo.values(), key=lambda r: (r["position"], r["text_sha256"])),
    )
    print(
        len(fresh),
        "additional items",
        Counter(r["method"] for r in fresh),
        len(todo),
        "unique pending",
    )
    rows = [r for group in docs.values() for r in group]
    assert len({review.key(r) for r in rows}) == len(
        {(review.key(r), r["reading"]) for r in rows}
    )
    export_csv(ROOT / f"{name}_translations.csv", rows)
    for p in points:
        group = docs[Path(p["path"])]
        counts = Counter(r["reading"] for r in group)
        assert sum(r["correct"] for r in group) == int(p["correct"])
        p["faithful"] = counts["faithful"] if not counts["pending"] else None
        p["qualified"] = counts["qualified"]
        p["error"] = counts["error"]
        p["pending"] = counts["pending"]
    export_csv(ROOT / f"{name}_points.csv", points)
    return points


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(73, 293), default=73)
    args = parser.parse_args()
    data = bank(args.seed)
    for p in data:
        if args.seed == 293 or p["checkpoint"] == "half":
            print(
                p["m"],
                p["x"],
                p["checkpoint"],
                p["correct"],
                p["faithful"],
                p["pending"],
            )
    if args.seed == 293 and not any(p["pending"] for p in data):
        from .substitution_accuracy_plot import FONT, plt, quarters

        curves = defaultdict(list)
        for p in data:
            curves[293, int(p["m"]), int(p["x"])].append(
                dict(
                    p,
                    fraction=float(p["fraction"]),
                    faithfulness_pct=100 * p["faithful"] / N,
                )
            )
        with plt.rc_context(FONT):
            quarters(curves, "faithfulness")
