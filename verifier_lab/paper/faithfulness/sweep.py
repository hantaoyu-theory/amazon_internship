"""Blinded translation queue and paired development comparison of the seven allocations."""

import argparse
from collections import Counter
from pathlib import Path

from supervision import clean_sweep as sweep
from supervision import compute

from . import verify_clean as verify
from .binary import export_csv

ROOT = sweep.ROOT
NOTES = Path(__file__).with_suffix(".tsv")
BASELINE = "sft"
SETS = verify.SETS
METRICS = ("correct", "faithful", "equivalent", "structural")


def labels(bank):
    known = verify.notes(bank)
    fresh = {}
    for r in verify.sheet(NOTES):
        key = (r["id"], r["text_sha256"])
        assert key not in known and key not in fresh
        assert r["id"] in bank and len(key[1]) == 64 and r["reading_note"].strip()
        assert r["reading"] in ("faithful", "qualified", "error")
        assert (
            r["query_reading"] == "faithful"
            or r["reading"] == r["query_reading"] == "error"
        )
        fresh[key] = {k: r[k] for k in ("reading", "query_reading", "reading_note")}
    return known, fresh


def paths():
    out = {BASELINE: sweep.VERIFIED / "continued_sft_active.jsonl"}
    for e in sweep.EPOCHS:
        out[f"before{e}"] = sweep.output(e, "prefix")
        out[f"after{e}"] = sweep.output(e, "final")
    return out


def collect(bank, partial=False):
    raw = {}
    for tag, path in paths().items():
        if partial and not path.exists():
            continue
        rows = verify.index(verify.lines(path), bank)
        assert all(set(v) == {"id", "tokens", "text"} for v in rows.values())
        raw[tag] = rows
    return raw


def queue():
    bank = verify.source("dev")
    old, new = labels(bank)
    raw = collect(bank, True)
    known = old | new
    fresh = {}
    for items in raw.values():
        for k, r in items.items():
            key = verify.identity(k, r["text"])
            if key not in known:
                fresh[key] = {
                    "id": k,
                    "text_sha256": key[1],
                    "context": bank[k]["context"],
                    "statement": bank[k]["statement"],
                    "text": r["text"],
                }
    compute.save(ROOT / "pending.json", [fresh[k] for k in sorted(fresh)])
    print(
        len(raw),
        "checkpoints",
        len(new),
        "new reviews completed",
        len(fresh),
        "remaining",
        Counter(k[0].split(":")[0] for k in fresh),
    )


def counts(rows, ds):
    selected = [x for x in rows.values() if ds == "all" or x["dataset"] == ds]
    assert len(selected) == (96 if ds == "all" else 32)
    return {
        "n": len(selected),
        **{m: sum(int(x[m]) for x in selected) for m in METRICS},
        "qualified": sum(x["reading"] == "qualified" for x in selected),
        "errors": sum(x["reading"] == "error" for x in selected),
        "valid": sum(x["prediction"] in ("True", "False", "Unknown") for x in selected),
        "errors_with_correct_verdict": sum(
            x["reading"] == "error" and x["correct"] for x in selected
        ),
    }


def comparison(a, b):
    d = verify.diff(a, b)
    return dict(
        text_changes=len(d["text"]),
        prediction_changes=len(d["prediction"]),
        **{
            f"{key}_{event}": len(d[key][event])
            for key in METRICS
            for event in ["gained", "lost"]
        },
    )


def review_available(partial):
    bank = verify.source("dev")
    old, new = labels(bank)
    ratings = old | new
    raw = collect(bank, partial)
    scores = {}
    seen = set()
    cache = {}
    for name, items in raw.items():
        keys = {k: verify.identity(k, x["text"]) for k, x in items.items()}
        if partial and any(v not in ratings for v in keys.values()):
            continue
        scores[name] = {}
        for k, x in items.items():
            uid = keys[k]
            seen.add(uid)
            if uid not in cache:
                cache[uid] = verify.score(k, x, bank[k], ratings)
            scores[name][k] = dict(cache[uid], tokens=x["tokens"])
    if not partial:
        assert set(new) <= seen and len(scores) == 13
    # The same texts and ID-level scores must reproduce the prior verified comparison.
    saved = verify.read(sweep.VERIFIED / "counts.json")["totals"]
    for name, ref in [
        ("before3", "initial"),
        ("after3", "binary_grpo_active"),
        ("sft", "continued_sft_active"),
    ]:
        assert verify.summarize(scores[name]) == saved[ref]
    return scores, {
        "outputs": sum(len(x) for x in scores.values()),
        "distinct": len(seen),
        "previously_read": len(seen & old.keys()),
        "new_reviews": len(seen & new.keys()),
    }


def table(scores):
    return [
        dict(checkpoint=tag, dataset=ds, **counts(rows, ds))
        for tag, rows in scores.items()
        for ds in ("all", *SETS)
    ]


def status():
    scores, info = review_available(True)
    print(info)
    for row in table(scores):
        if row["dataset"] == "all":
            print(row["checkpoint"], *[row[m] for m in METRICS])
    for e in sweep.EPOCHS:
        if f"before{e}" in scores and f"after{e}" in scores:
            print(e, comparison(scores[f"before{e}"], scores[f"after{e}"]))


def replay_training(epochs):
    """Cross-check parseable training rollouts using a second equivalence test."""
    bank = verify.source("train")
    totals = Counter()
    for e in epochs:
        for row in verify.lines(sweep.end(e) / "samples.jsonl"):
            totals["rollouts"] += 1
            if row["reason"] == "invalid":
                assert row["reward"] == 0
                totals["invalid"] += 1
                continue
            k = row["id"]
            ds = k.split(":")[0]
            text = verify.naming.clean_text(ds, row["text"])
            assert verify.independent(ds, bank[k], text) == row["reward"], (e, k)
            totals["checked"] += 1
            totals["passed"] += row["reward"]
    return dict(totals)


def report():
    info = verify.read(ROOT / "training.json")
    training = replay_training(sweep.EPOCHS)
    totals = [r["groups"]["all"] for r in info["grpo"]]
    assert training["rollouts"] == sum(r["samples"] for r in totals)
    assert training["passed"] == sum(r["passes"] for r in totals)
    visits = []
    for obj in info["grpo"]:
        e = obj["epoch"]
        audit = verify.read(ROOT / f"e{e}" / "audit.json")
        assert audit["adapter_sha256"] == obj["adapter_sha256"]
        for j, (key, hits) in enumerate(audit["visits"], 1):
            visits.append(
                {
                    "sft_epochs": e,
                    "visit": j,
                    "dataset": key.split(":")[0],
                    "id": key,
                    "passes": hits,
                    "mixed": int(0 < hits < 4),
                }
            )
    assert 4 * len(visits) == training["rollouts"]
    export_csv(ROOT / "visits.csv", visits)
    export_csv(
        ROOT / "groups.csv",
        [
            dict(sft_epochs=obj["epoch"], scope=scope, dataset=ds, **counts)
            for obj in info["grpo"]
            for scope in ("groups", "common_prompts", "first_batch")
            for ds, counts in obj[scope].items()
        ],
    )
    scores, review = review_available(False)
    summaries = table(scores)
    export_csv(ROOT / "checkpoints.csv", summaries)
    export_csv(
        ROOT / "translations.csv",
        [
            dict(checkpoint=tag, **items[k])
            for k in sorted(scores[BASELINE])
            for tag, items in scores.items()
        ],
    )
    rows = []
    changes = {}
    for obj in info["grpo"]:
        e = obj["epoch"]
        tag = "after" + str(e)
        before = scores["before" + str(e)]
        after = scores[tag]
        fields = ("sft_flops", "grpo_flops", "total_flops", "zero_advantage_flops")
        rows.append(
            dict(
                checkpoint=tag,
                sft_epochs=e,
                sft_updates=sweep.read(sweep.start(e) / "recipe.json")["steps"]
                + (sweep.read(sweep.start(3) / "recipe.json")["steps"] if e > 3 else 0),
                sft_fraction=obj["share"],
                **{k: obj[k] for k in fields},
                grpo_batches=obj["batches"],
                grpo_updates=obj["updates"],
                **obj["groups"]["all"],
                **counts(after, "all"),
            )
        )
        changes[tag] = {
            "against_start": verify.diff(before, after),
            "against_sft": verify.diff(scores[BASELINE], after),
        }
    base = info["continued_sft"]
    control = dict.fromkeys(rows[0], "")
    control.update(
        checkpoint=BASELINE,
        sft_epochs=3 + base["visits"] / sweep.COUNT,
        sft_updates=sweep.read(sweep.start(3) / "recipe.json")["steps"]
        + base["updates"],
        sft_fraction=1,
        sft_flops=base["flops"],
        grpo_flops=0,
        zero_advantage_flops=0,
        grpo_batches=0,
        grpo_updates=0,
        total_flops=base["flops"],
        **counts(scores[BASELINE], "all"),
    )
    rows.append(control)
    export_csv(ROOT / "summary.csv", rows)
    pairs = []
    for ref in [BASELINE, "switch"]:
        for e in sweep.EPOCHS:
            name = f"after{e}"
            start = ref if ref == BASELINE else f"before{e}"
            pairs.append(
                dict(
                    start=start, finish=name, **comparison(scores[start], scores[name])
                )
            )
    export_csv(ROOT / "paired.csv", pairs)
    compute.save(
        ROOT / "comparison.json",
        {"counts": summaries, "review": review, "changes": changes, "replay": training},
    )
    print("Verified all saved endpoints and switches", review, training)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["queue", "status", "report"])
    args = p.parse_args()
    {"queue": queue, "status": status, "report": report}[args.action]()
