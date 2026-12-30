"""Half-compute diagnostics on the largest data pools, kept outside the main analysis."""

from collections import Counter

from supervision import benchmark
from supervision import substitution as ex
from supervision.substitution_fixed_sft import LIMIT, ROOT, folder

from . import substitution as review
from .binary import export_csv
from .substitution_audit import verify
from .substitution_paths import FIXED


def diagnostics():
    assert FIXED
    dev = ex.pilot.dev()
    source = review.solo.sources(review.DS)
    part = []
    runs = []
    for m in ex.GOLD:
        arm = "sft" if m == 512 else f"v{LIMIT}"
        base = folder(73, m, arm)
        path = base / "half"
        if not (path / "evaluation.json").exists():
            continue
        snap = ex.read(path / "done.json")
        meta = ex.read(path / "evaluation.json")
        assert meta == {
            "outputs": ex.sha(path / "dev.jsonl"),
            "dev": ex.digest(dev),
            "adapter": ex.sha(path / ex.AD),
        }
        assert meta["adapter"] == snap["adapter"]
        log = ex.lines(base / "train.jsonl")
        at = log[snap["step"] - 1]
        assert snap["stage_flops"] == at["cumulative_stage_flops"]
        ratio = snap["stage_flops"] / ex.read(base / "done.json")["stage_flops"]
        assert abs(ratio - 0.5) < 0.04
        half = ex.lines(path / "dev.jsonl")
        full = ex.lines(base / "dev.jsonl")
        assert ex.ids(half) == ex.ids(full) == list(source)
        for i, (q, r) in enumerate(zip(half, full, strict=True), 1):
            x = source[q["id"]]
            verify(q["id"], q["text"], q["prediction"])
            assert r["prediction"] == benchmark.outcome(review.DS, r["text"])
            part.append(
                {
                    "m": m,
                    "arm": arm,
                    "position": i,
                    "id": q["id"],
                    "context": x["context"],
                    "statement": x["statement"],
                    "verdict": x["verdict"],
                    "text": q["text"],
                    "text_sha256": review.solo.checks.sha(q["text"].encode()),
                    "prediction": q["prediction"],
                    "correct": int(q["prediction"] == x["verdict"]),
                    "final_correct": int(r["prediction"] == x["verdict"]),
                }
            )
        runs.append((m, arm, snap["step"], ratio, part[-150:]))
    if not runs:
        return []
    todo = review.annotate(part)
    # Exact duplicates in the fully adjudicated fixed-budget run have already been read.
    prior = {
        review.key(r): r
        for r in review.solo.checks.sheet(ROOT / "translations.csv")
        if r["reading"] != "pending"
    }
    for r in part:
        if r["reading"] == "pending" and (match := prior.get(review.key(r))):
            assert r["text"] == match["text"] and r["id"] == match["id"]
            r.update(
                reading=match["reading"],
                reading_note=match["reading_note"],
                method="previous",
            )
            todo.pop(review.key(r), None)
    ex.save(
        ROOT / "half_pending.json",
        sorted(todo.values(), key=lambda r: (r["position"], r["text_sha256"])),
    )
    export_csv(ROOT / "half_translations.csv", part)
    summary = []
    for m, arm, step, ratio, rows in runs:
        c = Counter(r["reading"] for r in rows)
        end = [
            r
            for r in review.solo.checks.sheet(ROOT / "translations.csv")
            if int(r["seed"]) == 73 and int(r["m"]) == m and r["arm"] == arm
        ]
        assert ex.ids(end) == ex.ids(rows)
        summary.append(
            {
                "m": m,
                "arm": arm,
                "step": step,
                "fraction": ratio,
                "correct": sum(r["correct"] for r in rows),
                "final_correct": sum(r["final_correct"] for r in rows),
                "faithful": c["faithful"] if not c["pending"] else None,
                "final_faithful": sum(r["reading"] == "faithful" for r in end)
                if all(r["reading"] != "pending" for r in end)
                else None,
                "pending": c["pending"],
            }
        )
    export_csv(ROOT / "half.csv", summary)
    return summary


if __name__ == "__main__":
    for r in diagnostics():
        print(r)
