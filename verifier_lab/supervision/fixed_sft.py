"""Equal total SFT FLOPs with inverse-size optimizer step counts.

The 128-question policies, including their initial adapters and evaluations,
are immutable anchors. Refit both phases for smaller pools.
"""

import argparse
import itertools
import random
from pathlib import Path

from . import flops
from . import solo_sft as base
from .run_regimes import exclusive

ROOT = Path("runs/fixed_sft/s73")
SEED, DEV, SIZES = base.SEED, base.DEV, base.SIZES
JOBS = base.JOBS
ANCHOR = max(SIZES)
TARGET = ANCHOR * flops.TARGET_PER_PROBLEM
STAGES = ("initial", "continued_sft")
read, save, sha = base.read, base.save, base.sha


def path(ds, n):
    return base.path(ds, n, root=base.ROOT if n == ANCHOR else ROOT)


def split_batches(length, steps):
    """Distribute larger batches throughout an epoch."""
    assert 1 <= steps <= length
    bounds = [round(i * length / steps) for i in range(steps + 1)]
    return [b - a for a, b in itertools.pairwise(bounds)]


def plan(spec, anchor):
    n = len(spec["ids"])
    factor = ANCHOR // n
    assert n in SIZES and factor > 1
    passes = 3 * factor
    warm = split_batches(n, anchor["initial"]["steps"] // 3) * passes
    costs = spec["costs"]
    spent = sum(costs.values()) * passes
    lengths = []
    # Retain the usual seeded example order. Round the very last example
    # to the closest FLOP boundary; only then determine batch boundaries.
    while spent < TARGET:
        order = spec["ids"].copy()
        random.Random(f"timed:{SEED}:{len(lengths)}").shuffle(order)
        used = 0
        for k in order:
            if 2 * (TARGET - spent) < costs[k]:
                break
            spent += costs[k]
            used += 1
        if used:
            lengths.append(used)
        if used < n:
            assert 2 * abs(spent - TARGET) <= costs[order[used]]
            break
    assert abs(spent / TARGET - 1) < 0.001
    total = sum(lengths)
    steps = anchor["continued_sft"]["steps"] * factor
    seen = 0
    batches = []
    for i, length in enumerate(lengths):
        seen += length
        # Reserve at least one update for each following partial epoch.
        end = min(round(seen * steps / total), steps - (len(lengths) - i - 1))
        batches.extend(split_batches(length, end - len(batches)))
    assert len(warm) == anchor["initial"]["steps"] * factor
    assert len(batches) == steps and sum(batches) == total
    return {"initial": warm, "continued_sft": batches}, spent


def audit(ds, n):
    root = base.ROOT if n == ANCHOR else ROOT
    result = base.audit(ds, n, root=root)
    design = read(ROOT / "design.json")
    anchor = design["anchors"][ds]["audit"]
    for stage in STAGES:
        assert result[stage]["steps"] * n == anchor[stage]["steps"] * ANCHOR
    assert result["initial"]["visits"] == 3 * ANCHOR
    assert result["target_flops"] == TARGET
    assert result["total_flops"] == design["expected_flops"][ds][str(n)]
    assert abs(result["deviation"]) < 0.001
    return result


def validate_output(ds, n, result):
    d = path(ds, n)
    m = read(d / "evaluation.json")
    design = read(ROOT / "design.json")
    assert m["outputs_sha256"] == sha(d / "final.jsonl")
    assert m["adapter"] == result["continued_sft"]["adapter"] and m["active"]
    assert m["initial"] == result["initial"]["adapter"]
    assert m["dev_sha256"] == design["dev"][ds]["sha256"]
    if n == ANCHOR:
        assert m == design["anchors"][ds]["evaluation"]


def preflight():
    base.preflight()
    design = read(base.ROOT / "design.json")
    assert design.pop("per_question") * ANCHOR == TARGET
    design.pop("batch")
    design.update(target_flops=TARGET, anchors={}, expected_flops={})
    for ds, sets in design["training"].items():
        anchor = base.audit(ds, ANCHOR)
        eval_meta = read(path(ds, ANCHOR) / "evaluation.json")
        design["anchors"][ds] = {
            "path": str(path(ds, ANCHOR)),
            "audit": anchor,
            "evaluation": eval_meta,
        }
        design["expected_flops"][ds] = {str(ANCHOR): anchor["total_flops"]}
        for n in SIZES[:-1]:
            spec = sets[str(n)]
            schedule, spent = plan(spec, anchor)
            assert spec["ids"] == sets[str(ANCHOR)]["ids"][:n]
            spec.update(schedule=schedule, target_flops=TARGET)
            design["expected_flops"][ds][str(n)] = spent
            print(
                ds,
                n,
                "steps",
                *(len(schedule[s]) for s in STAGES),
                "visits",
                *(sum(schedule[s]) for s in STAGES),
                "max batch",
                *(max(schedule[s]) for s in STAGES),
                "FLOPs",
                spent,
            )
    p = ROOT / "design.json"
    if p.is_file():
        assert read(p) == design
    else:
        save(p, design)
    for ds in design["training"]:
        validate_output(ds, ANCHOR, audit(ds, ANCHOR))


def run():
    with exclusive(SEED, False) as (check, invoke):
        preflight()
        for ds, n in JOBS:
            check()
            d = path(ds, n)
            if n != ANCHOR and not (d / "audit.json").is_file():
                invoke("supervision.fixed_sft", "fit", ds, n)
            a = audit(ds, n)
            if n != ANCHOR and not (d / "evaluation.json").is_file():
                invoke("supervision.fixed_sft", "evaluate", ds, n)
            validate_output(ds, n, a)
            print("Reused" if n == ANCHOR else "Finished", ds, n, flush=True)
        save(
            ROOT / "finished.json",
            {"jobs": JOBS, "split": "dev", "target_flops": TARGET},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "preflight", "fit", "evaluate"])
    parser.add_argument("ds", nargs="?", choices=base.bench.SETS)
    parser.add_argument("n", nargs="?", type=int, choices=SIZES[:-1])
    parser.add_argument("--seed", type=int, choices=[SEED], default=SEED)
    args = parser.parse_args()
    if args.action in ("run", "preflight"):
        {"run": run, "preflight": preflight}[args.action]()
    else:
        {"fit": base.fit, "evaluate": base.evaluate}[args.action](
            args.ds, args.n, root=ROOT
        )
