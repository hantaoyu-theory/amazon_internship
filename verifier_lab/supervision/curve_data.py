"""Build chart data and validate the held-out and training measurements."""

import csv
from collections import Counter, defaultdict
from math import isclose, isfinite
from statistics import mean

from .benchmark import SETS, rows
from .curve_train import ARMS, ROOT, costs, folder, original, read
from .train import GROUP

DEST = ROOT / "report"
LABEL = {
    "warm": "Initial SFT repeat",
    "sft": "Continued SFT",
    "sft_grpo": "SFT + RL",
    "sft_opd": "SFT + OPD",
}


def coordinates(b, nb, u, nu, cost, total):
    return {
        "batch": b,
        "batches": nb,
        "step_pct": 100 * b / nb if nb else 0.0,
        "updates": u,
        "total_updates": nu,
        "update_pct": 100 * u / nu if nu else 0.0,
        "stage_flops": cost,
        "total_stage_flops": total,
        "flop_pct": 100 * cost / total if total else 0.0,
    }


def stage(n, arm, archived=False):
    root = original(n, arm) if archived else folder(n, arm)
    log = read(root / "train.jsonl")
    total = sum(costs(x, arm) for x in log)
    nu = sum(x["updates"] for x in log)
    cost = u = 0
    axis = {0: coordinates(0, len(log), 0, nu, 0, total)}
    for i, row in enumerate(log, 1):
        cost += costs(row, arm)
        u += row["updates"]
        assert i == row["step"]
        axis[i] = coordinates(i, len(log), u, nu, cost, total)
    return root, log, axis


def rewards(samples, truth, ids, group):
    assert [r["id"] for r in samples] == [k for k in ids for _ in range(group)]
    result = defaultdict(Counter)
    for i, k in enumerate(ids):
        g = samples[i * group : (i + 1) * group]
        result[k.split(":")[0]][sum(r["prediction"] == truth[k] for r in g)] += 1
    return result


def training(n, arm, truth, archived=False):
    root, log, axis = stage(n, arm, archived)
    obs = read(root / "observations.jsonl") if not archived else [None] * len(log)
    rl = arm == "sft_grpo"
    online = rl or arm == "sft_opd"
    samples = defaultdict(list)
    if online:
        for x in read(root / "samples.jsonl"):
            samples[x["step"] + 1].append(x)
    for i, (row, o) in enumerate(zip(log, obs, strict=True), 1):
        ids = row["ids"] if archived else o["ids"]
        if not archived:
            assert (
                o["stage_flops"] == axis[i]["stage_flops"]
                and o["updates"] == axis[i]["updates"]
            )
            assert o["step"] == i and ids == row.get("ids", ids)
        hist = rewards(samples[i], truth, ids, GROUP if rl else 1) if online else {}
        counts = Counter(k.split(":")[0] for k in ids)
        if rl:
            assert (
                sum(sum(h[j] for j in range(1, GROUP)) for h in hist.values())
                == row["variable_groups"]
            )
        by = defaultdict(list)
        if not archived:
            for k, j, v, t in o["samples"]:
                by[k.split(":")[0], j].append(v)
            if "loss" in row:
                loss = sum(sum(by[ds, int(rl)]) for ds in SETS) / row["prompts"]
                assert isclose(loss, row["loss"], rel_tol=1e-7, abs_tol=1e-12), (
                    arm,
                    i,
                    loss,
                    row["loss"],
                )
        for ds in SETS:
            count = counts[ds]
            if not count:
                continue
            h = hist.get(ds, Counter())
            mixed = sum(h[j] for j in range(1, GROUP)) if rl else None
            successes = sum(j * v for j, v in h.items()) if online else None
            draws = count * (GROUP if rl else 1)
            values = by[ds, int(rl)]
            if not archived:
                assert len(values) == (mixed * GROUP if rl else count)
            yield dict(
                problems=n * 3,
                arm=arm,
                dataset=ds,
                source="original" if archived else "repeat",
                **axis[i],
                visits=count,
                draws=draws,
                active_groups=mixed,
                active_fraction=mixed / count if rl else None,
                successes=successes,
                reward=successes / draws if online else None,
                loss=sum(values) / draws if values else None,
                active_loss=mean(values) if values else None,
                first_loss=sum(by[ds, 0]) / draws if by[ds, 0] else None,
            )


def heldout(dest, ids, baseline):
    losses = read(dest / "dev_nll.jsonl")
    assert len(losses) == len(ids) and {x["id"] for x in losses} == ids
    preds = (
        read(dest / "dev_greedy.jsonl") if (dest / "dev_greedy.jsonl").exists() else []
    )
    if preds:
        assert [x["id"] for x in preds] == [x["id"] for x in losses]
        assert all(x["y"] == baseline[x["id"]]["y"] for x in preds)
    for ds in (*SETS, "all"):
        a = [x for x in losses if ds in ("all", x["dataset"])]
        b = [x for x in preds if ds in ("all", x["dataset"])]
        assert len(a) == (96 if ds == "all" else 32)
        assert all(isfinite(x["nll"]) and x["nll"] >= 0 for x in a)
        correct = sum(x["y"] == x["prediction"] for x in b)
        changes = [
            int(x["y"] == x["prediction"])
            - int(x["y"] == baseline[x["id"]]["prediction"])
            for x in b
        ]
        yield {
            "dataset": ds,
            "count": len(a),
            "dev_loss": mean(x["nll"] for x in a),
            "token_pooled_loss": sum(x["nll_sum"] for x in a)
            / sum(x["tokens"] for x in a),
            "correct": correct if b else None,
            "gains_from_shared": changes.count(1) if b else None,
            "regressions_from_shared": changes.count(-1) if b else None,
            "accuracy": correct / len(b) if b else None,
            "structure": mean(x["structure"] for x in b) if b else None,
            "valid": mean(x["prediction"] in ("True", "False", "Unknown") for x in b)
            if b
            else None,
        }


def gather():
    truth = {
        x["id"]: x["verdict"] for ds in SETS for x in rows(ds, "train", "verdicts")
    }
    ids = {x["id"] for x in read(original(64, "warm") / "dev.jsonl")}
    assert len(ids) == 96 and not ids.intersection(truth)
    dev, train = [], []
    for n in [64, 256]:
        base = ROOT / f"n{n}"
        shared = {x["id"]: x for x in read(original(n, "warm") / "dev.jsonl")}
        assert shared.keys() == ids
        for arm in ARMS:
            if arm in ("sft_grpo", "sft_opd"):
                train.extend(training(n, arm, truth, True))
            root = folder(n, arm)
            done = (root / "complete.json").exists()
            paths = []
            if done:
                train.extend(training(n, arm, truth))
                _, _, axis = stage(n, arm)
                paths.extend(
                    (p, "repeat", axis[int(p.name[4:])])
                    for p in sorted((root / "evaluation").glob("step*"))
                )
            else:
                _, _, axis = stage(n, arm, True)
            paths.append(
                (ROOT / "base" if arm == "warm" else base / "initial", "start", axis[0])
            )
            _, _, old = stage(n, arm, True)
            paths.append(
                (
                    base / "initial" if arm == "warm" else base / "original" / arm,
                    "original",
                    old[len(old) - 1],
                )
            )
            for path, source, point in paths:
                if (path / "dev_nll.jsonl").exists():
                    for row in heldout(path, ids, shared):
                        dev.append(
                            dict(problems=3 * n, arm=arm, source=source, **point, **row)
                        )
    return dev, train


def csvfile(path, data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)
    tmp.replace(path)


def main():
    dev, train = gather()
    DEST.mkdir(parents=True, exist_ok=True)
    csvfile(DEST / "development.csv", dev)
    csvfile(DEST / "training.csv", train)
    print(len(dev), len(train))
    return dev, train


if __name__ == "__main__":
    main()
