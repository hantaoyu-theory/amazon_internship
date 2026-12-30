"""Paired summaries for the common development panel and repeated training questions."""

import json
from collections import defaultdict
from statistics import mean

import numpy as np

from .benchmark import SETS, rows
from .curve_data import DEST, csvfile, gather, stage
from .curve_eval import paths
from .curve_train import ARMS, ROOT, folder, original, read
from .train import LIMIT


def by_id(path, ds, metric):
    return {
        r["id"]: r["nll"] if metric == "dev_nll" else int(r["prediction"] == r["y"])
        for r in read(path / (metric + ".jsonl"))
        if r["dataset"] == ds
    }


def paired(a, b):
    """Difference in mean response NLL with a fixed-seed paired question bootstrap."""
    assert a.keys() == b.keys() and len(a) == 32
    delta = np.array([b[k] - a[k] for k in sorted(a)])
    rng = np.random.default_rng(73)
    boot = delta[rng.integers(len(delta), size=(10000, len(delta)))].mean(axis=1)
    low, high = np.quantile(boot, [0.025, 0.975])
    return {
        "delta": delta.mean(),
        "lower": low,
        "upper": high,
        "improved": int((delta < 0).sum()),
    }


def comparisons(dev):
    for n in (64, 256):
        base = ROOT / f"n{n}" / "initial"
        for arm in ARMS[1:]:
            root = folder(n, arm)
            for ds in SETS:
                points = sorted(
                    [
                        r
                        for r in dev
                        if r["arm"] == arm
                        and r["problems"] == 3 * n
                        and r["dataset"] == ds
                        and r["source"] == "repeat"
                        and r["accuracy"] is not None
                    ],
                    key=lambda r: r["batch"],
                )
                if not points or points[-1]["step_pct"] < 100:
                    continue
                assert len(points) == 5

                def source(p, kind, base=base, root=root, ds=ds):
                    return by_id(
                        base
                        if p is None
                        else root / "evaluation" / f"step{p['batch']:04d}",
                        ds,
                        kind,
                    )

                for left, right in [(None, points[-1]), (points[-2], points[-1])]:
                    a, b = (source(p, "dev_nll") for p in (left, right))
                    x, y = (source(p, "dev_greedy") for p in (left, right))
                    assert x.keys() == y.keys() == a.keys()
                    yield {
                        "problems": 3 * n,
                        "arm": arm,
                        "dataset": ds,
                        "from_pct": left["step_pct"] if left else 0.0,
                        "to_pct": right["step_pct"],
                        "start_nll": mean(a.values()),
                        "end_nll": mean(b.values()),
                        **paired(a, b),
                        "correct_before": sum(x.values()),
                        "correct_after": sum(y.values()),
                        "gains": sum(y[k] > x[k] for k in x),
                        "regressions": sum(y[k] < x[k] for k in x),
                    }


def repeat_loss(n, arm):
    # Match on training question to reduce noise from a changing minibatch mix.
    # Student-generated prefixes can still change in OPD.
    vals = defaultdict(list)
    for batch in read(folder(n, arm) / "observations.jsonl"):
        for k, j, v, t in batch["samples"]:
            assert j == 0
            vals[k].append(v)
    for ds in SETS:
        pairs = [v for k, v in vals.items() if k.startswith(ds + ":") and len(v) > 1]
        if pairs:
            yield {
                "problems": 3 * n,
                "arm": arm,
                "dataset": ds,
                "questions_revisited": len(pairs),
                "first": mean(v[0] for v in pairs),
                "last": mean(v[-1] for v in pairs),
                "improved": sum(v[0] > v[-1] for v in pairs),
            }


def repeat_rollouts():
    """Use the sampled OPD training trajectories from both the repeat and the original."""
    truth = {
        r["id"]: r["verdict"] for ds in SETS for r in rows(ds, "train", "verdicts")
    }
    for n in (64, 256):
        for source, lookup in (("repeat", folder), ("original", original)):
            visits = defaultdict(list)
            for x in read(lookup(n, "sft_opd") / "samples.jsonl"):
                visits[x["id"]].append(x)
            for ds in SETS:
                pairs = [
                    v
                    for k, v in visits.items()
                    if k.startswith(ds + ":") and len(v) > 1
                ]
                assert all(len(v) == 2 and v[0]["step"] < v[1]["step"] for v in pairs)
                for j in (0, 1):
                    group = [v[j] for v in pairs]
                    invalid = [r for r in group if r["prediction"] == "Invalid"]
                    yield {
                        "problems": n * 3,
                        "arm": "sft_opd",
                        "source": source,
                        "dataset": ds,
                        "visit": j + 1,
                        "questions": len(group),
                        "correct": sum(
                            r["prediction"] == truth[r["id"]] for r in group
                        ),
                        "invalid": len(invalid),
                        "invalid_at_token_cap": sum(
                            r["response_tokens"] >= LIMIT for r in invalid
                        ),
                    }


def check_complete(dev, train):
    for n in (64, 256):
        parent = original(n, "warm")
        prefix_cost = stage(n, "warm", True)[2]
        initial = prefix_cost[len(prefix_cost) - 1]["stage_flops"]
        for arm in ARMS:
            root, log, axis = stage(n, arm)
            selected = {k for k, _ in paths(n, arm)}
            assert len(selected) >= (6 if arm == "warm" else 8)
            recipe = json.loads((root / "recipe.json").read_text())
            ref = json.loads((parent / "recipe.json").read_text())
            assert sorted(recipe["ids"]) == sorted(ref["ids"])
            assert len(set(recipe["ids"])) == n * 3
            assert {
                k for r in read(root / "observations.jsonl") for k in r["ids"]
            } == set(ref["ids"])
            final = axis[len(log)]
            assert all(final[k] == 100 for k in ("step_pct", "update_pct", "flop_pct"))
            if arm != "warm":
                assert recipe["ad"] == str(parent)
                assert recipe["stage_flops"] == final["stage_flops"]
                assert (
                    abs((initial + recipe["stage_flops"]) / (n * 3 * 25e12) - 1) < 0.05
                )
            for ds in (*SETS, "all"):
                points = [
                    r
                    for r in dev
                    if r["problems"] == 3 * n and r["arm"] == arm and r["dataset"] == ds
                ]
                assert len([r for r in points if r["source"] == "start"]) == 1
                assert len([r for r in points if r["source"] == "original"]) == 1
                new = [r for r in points if r["source"] == "repeat"]
                assert {r["batch"] for r in new} == selected, (n, arm, ds, len(new))
                assert sum(r["accuracy"] is not None for r in new) == (
                    0 if arm == "warm" else 5
                )
                assert max(r["step_pct"] for r in new) == 100
            ts = [
                r
                for r in train
                if r["problems"] == 3 * n
                and r["arm"] == arm
                and r["source"] == "repeat"
            ]
            print(
                n * 3,
                arm,
                "batches",
                len(log),
                "updates",
                final["updates"],
                "visits",
                sum(x["visits"] for x in ts),
                "total PFLOP",
                round(
                    (final["stage_flops"] + (0 if arm == "warm" else initial)) / 1e15, 3
                ),
            )


def main():
    dev, train = gather()
    check_complete(dev, train)
    csvfile(DEST / "paired_development.csv", list(comparisons(dev)))
    csvfile(DEST / "revisited_rollouts.csv", list(repeat_rollouts()))
    csvfile(
        DEST / "revisited_training.csv",
        [
            r
            for n in [64, 256]
            for arm in ("sft", "sft_opd")
            for r in repeat_loss(n, arm)
        ],
    )


if __name__ == "__main__":
    main()
