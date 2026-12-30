"""Audit two prompt calibration runs and the separate early warm-start pilot."""

import json
import re
from collections import Counter
from pathlib import Path

from .benchmark import SETS, dataset, outcome


def read(p):
    return [json.loads(line) for line in Path(p).read_text().splitlines()]


def calibration(path, bank):
    records = read(path)[: len(bank)]
    assert len(records) == len(bank)
    stats = Counter(
        {
            "rewarded": 0,
            "rewarded_with_placeholder_name": 0,
            "rewarded_with_placeholder_query": 0,
        }
    )
    for r in records:
        x = bank[r["id"]]
        assert x["y"] == r["y"] and len(r["samples"]) == 4
        assert not re.search(r"\b(Ada|Bo)\b", x["context"] + " " + x["statement"])
        hits = 0
        for s in r["samples"]:
            text = s["text"]
            pred = outcome(r["dataset"], text)
            assert pred == s["prediction"]
            stats["outputs"] += 1
            stats["valid"] += pred in ("True", "False", "Unknown")
            if pred == r["y"]:
                hits += 1
                stats["rewarded"] += 1
                stats["rewarded_with_placeholder_name"] += bool(
                    re.search(r"\b(Ada|Bo)\b", text)
                )
                stats["rewarded_with_placeholder_query"] += text.strip().endswith(
                    "⊢ calm(Bo)"
                )
        stats["covered"] += hits > 0
        stats["mixed"] += 0 < hits < 4
    return stats


def run():
    bank = {x["id"]: x for ds in SETS for x in dataset(ds, "train", 16, "grpo", 73)}
    raw = calibration("runs/regimes/s73/pool.jsonl", bank)
    layout = calibration("runs/regimes/layout/s73/pool.jsonl", bank)
    assert (
        {r["id"] for r in read("runs/regimes/layout/s73/pool.jsonl")[:48]}
        == {r["id"] for r in read("runs/regimes/s73/pool.jsonl")[:48]}
        == set(bank)
    )
    extra = {
        x["id"]: x["y"] for ds in SETS for x in dataset(ds, "train", 16, "grpo", 73, 16)
    }
    records = read("runs/fol/s73/grpo16/samples.jsonl")
    assert len(records) == 192 and all(
        sum(r["id"] == k for r in records) == 4 for k in extra
    )
    hist = Counter(
        sum(r["id"] == k and r["prediction"] == y for r in records)
        for k, y in extra.items()
    )
    assert set(extra).isdisjoint(bank)
    result = {
        "seed": 73,
        "calibration_questions": len(bank),
        "original": raw,
        "copyable": layout,
        "separate_warm_pilot": {
            "warm_fol": 48,
            "new_verdicts": 48,
            "grpo_successes_per_group": dict(sorted(hist.items())),
        },
    }
    Path("supervision/calibration.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    run()
