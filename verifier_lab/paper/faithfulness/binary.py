"""Compare the shared SFT start, continued SFT and binary FOL GRPO on development."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from supervision import binary_grpo as run
from supervision import compute
from supervision.benchmark import SETS, metrics, outcome, render
from supervision.binary_reward import check
from supervision.fidelity import matches

from . import paired

METHODS = {
    "Initial SFT": run.INITIAL,
    "Continued SFT": run.SFT,
    "SFT + GRPO": run.MODEL,
}
READINGS = Path(__file__).with_suffix(".tsv")


def reviews(sources):
    old, hybrid = paired.annotations(sources, paired.load_runs(sources))
    notes = old | hybrid
    with READINGS.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            key = row.pop("id"), row.pop("text_sha256")
            assert key not in notes
            assert row["reading"] in ("qualified", "error", "faithful")
            assert row["query_reading"] in ("error", "faithful")
            assert row["query_reading"] == "faithful" or row["reading"] == "error"
            assert row["reading_note"].strip()
            notes[key] = row
    return notes, set(old) | set(hybrid)


def candidates(root, sources):
    rows = run.lines(root / "dev.jsonl")
    assert len(rows) == len(sources) == 96 and {r["id"] for r in rows} == set(sources)
    for row in rows:
        s = sources[row["id"]]
        assert row["dataset"] == s["dataset"] and row["y"] == s["verdict"]
    return rows


def pending():
    sources = paired.source_views()
    notes, _ = reviews(sources)
    missing = {}
    for root in METHODS.values():
        if not (root / "dev.metrics.json").exists():
            continue
        for x in candidates(root, sources):
            k = x["id"]
            key = paired.identity(k, x)
            if key not in notes:
                s = sources[k]
                missing[key] = [s["context"], s["statement"], x["text"]]
    for key, fields in sorted(missing.items()):
        print(*key)
        print(*fields, sep="\n")
    print(len(missing), "unreviewed distinct translations")


def evaluate(sources, notes, prior, method, root):
    rows = candidates(root, sources)
    structure = run.read(root / "dev.structure.json")
    results = {}
    for r in rows:
        k = r["id"]
        key = paired.identity(k, r)
        s = sources[k]
        ds = s["dataset"]
        pred = outcome(ds, r["text"])
        assert pred == r["prediction"]
        valid = pred in ("True", "False", "Unknown")
        r["structure"] = valid and matches(r["text"], s["ref"])
        assert r["structure"] == structure[k]
        reward, why = check(ds, render(s["ref"]), r["text"])
        if key not in notes:
            raise ValueError(f"Review the translation for {key} before scoring")
        note = notes[key]
        results[k] = {
            "method": method,
            "id": k,
            "dataset": ds,
            "context": s["context"],
            "statement": s["statement"],
            "text": r["text"],
            "text_sha256": key[1],
            "verdict": r["y"],
            "prediction": pred,
            "valid": valid,
            "correct": pred == r["y"],
            "equivalent": reward,
            "z3_reason": why,
            "faithful": note["reading"] == "faithful",
            **note,
            "review": "previous identical text" if key in prior else "new",
        }
    assert metrics(rows) == run.read(root / "dev.metrics.json")
    return results


def paired_counts(baseline, current, metric):
    out = {"wins": [], "losses": []}
    assert baseline.keys() == current.keys()
    for k, x in current.items():
        delta = int(x[metric]) - int(baseline[k][metric])
        if delta:
            out["wins" if delta > 0 else "losses"].append(k)
    return out


def summarize(group):
    readings = Counter(x["reading"] for x in group)
    assert len(group) in (32, 96)
    return {
        "n": len(group),
        **{
            metric: sum(int(x[metric]) for x in group)
            for metric in ("valid", "correct", "equivalent", "faithful")
        },
        "qualified": readings["qualified"],
        "error": readings["error"],
        "error_with_correct_verdict": sum(
            r["correct"] and r["reading"] == "error" for r in group
        ),
        "faithful_rejected": sum(r["faithful"] and not r["equivalent"] for r in group),
        "error_accepted": sum(
            r["reading"] == "error" and r["equivalent"] for r in group
        ),
        "previously_reviewed": sum(
            r["review"] == "previous identical text" for r in group
        ),
    }


def report(initial_only=False):
    sources = paired.source_views()
    notes, prior = reviews(sources)
    results = {}
    totals = {}
    for name, root in METHODS.items():
        if initial_only and root == run.MODEL:
            continue
        xs = evaluate(sources, notes, prior, name, root)
        results[name] = xs
        totals[name] = {
            ds: summarize([x for x in xs.values() if ds in ("all", x["dataset"])])
            for ds in (*SETS, "all")
        }
        print(name, totals[name]["all"])
    if initial_only:
        return
    baseline = results["Continued SFT"]
    grpo = results["SFT + GRPO"]
    paired_stats = {
        metric: paired_counts(baseline, grpo, metric)
        for metric in ("correct", "faithful", "equivalent")
    }
    changed = [k for k, r in grpo.items() if r["text"] != baseline[k]["text"]]
    meta = run.inputs()[2]
    sft = compute.audit(run.SEED, run.N, "sft", meta["ids"])
    audit = run.read(run.ROOT / "audit.json")
    assert sft["prefix_sha256"] == audit["prefix_sha256"] == meta["prefix_sha256"]
    assert sft["prefix_flops"] == audit["prefix_flops"] == meta["prefix_flops"]
    assert sft["matched"] and audit["matched"]
    assert totals["Continued SFT"]["all"]["correct"] == 89
    assert totals["Continued SFT"]["all"]["faithful"] == 72
    report_data = {
        "results": totals,
        "vs_continued_sft": paired_stats,
        "changed_text": changed,
        "flops": {
            "Initial SFT": audit["prefix_flops"],
            "Continued SFT": sft["flops"],
            "SFT + GRPO": audit["flops"],
        },
        "dev_sha256": {
            n: paired.digest((p / "dev.jsonl").read_bytes()) for n, p in METHODS.items()
        },
    }
    compute.save(run.ROOT / "comparison.json", report_data)
    values = [r for k in sources for method in METHODS for r in [results[method][k]]]
    export_csv(run.ROOT / "translations.csv", values)
    export_csv(
        run.ROOT / "summary.csv",
        [
            {"method": m, "dataset": ds, **row}
            for m, t in totals.items()
            for ds, row in t.items()
        ],
    )
    print(json.dumps(paired_stats, indent=2))
    print("different texts", len(changed))


def export_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["pending", "report", "initial"])
    args = p.parse_args()
    if args.action == "pending":
        pending()
    else:
        report(args.action == "initial")
