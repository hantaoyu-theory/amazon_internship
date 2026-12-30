"""Match model FLOPs or elapsed training time and unique problems across five recipes."""

import argparse
import datetime as dt
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

from . import flops, regimes
from .benchmark import SETS, dataset
from .coverage import prompts
from .run_regimes import exclusive
from .train import BATCH, STUDENT, balanced_epoch, evaluate, fit

BATCH_SIZE = 24
SECONDS_PER_PROBLEM = 2.5
TOLERANCE = 0.05
MODES = {**regimes.MODES, "sft": "sft"}
LRS = {"sft": 6e-5, "grpo": 5e-6, "opd_verdict": 2e-5}


def work(seed, unit="flops"):
    return Path({"seconds": "runs/compute", "flops": "runs/flops"}[unit]) / f"s{seed}"


def path(seed, n, arm, unit="flops"):
    return work(seed, unit) / f"n{n}" / arm


def save(file, x):
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(".tmp")
    tmp.write_text(x if isinstance(x, str) else json.dumps(x, indent=2))
    tmp.replace(file)


def target(n, unit="flops"):
    return (
        3
        * n
        * {"seconds": SECONDS_PER_PROBLEM, "flops": flops.TARGET_PER_PROBLEM}[unit]
    )


def matched(used, n, unit="flops"):
    return abs(used - target(n, unit)) <= TOLERANCE * target(n, unit)


def prefix_flops(parent):
    if not parent:
        return 0
    log = (Path(parent) / "train.jsonl").read_text().splitlines()
    return sum(sum(flops.estimate("warm", json.loads(s)).values()) for s in log)


def prefix(seed, n, arm, ids):
    if arm in regimes.VERDICT_ONLY:
        return "", 0.0, None
    parent = regimes.path(seed, n, "sft")
    recipe = json.loads((parent / "recipe.json").read_text())
    assert recipe["mode"] == "warm" and not recipe["ad"]
    assert recipe["experiment"]["arm"] == "sft" and recipe["ids"] == ids
    assert recipe["base"] == STUDENT and recipe["seed"] == seed
    assert recipe["batch"] == BATCH and recipe["epochs"] == 3 and recipe["lr"] == 1.6e-4
    assert recipe["experiment"]["verdicts_used"] == 0
    log = (parent / "train.jsonl").read_text().splitlines()
    assert len(log) == recipe["steps"] == 3 * len(ids) // BATCH
    seconds = json.loads(log[-1])["seconds"]
    assert seconds > 0
    sha = hashlib.sha256(
        (parent / "adapter_model.safetensors").read_bytes()
    ).hexdigest()
    return str(parent), seconds, sha


def train(arm, n, seed, unit="flops"):
    root = path(seed, n, arm, unit)
    if (root / "recipe.json").exists():
        return
    _, _, data, meta = regimes.prepare(arm, n, seed)
    mode = MODES[arm]
    parent, spent, digest = prefix(seed, n, arm, meta["ids"])
    meta.update(prefix_seconds=spent, prefix_sha256=digest, budget_unit=unit)
    if unit == "flops":
        spent = prefix_flops(parent)
        meta.update(target_flops=target(n, unit), prefix_flops=spent)
        options = {"flop_budget": target(n, unit) - spent}
    else:
        meta["target_seconds"] = target(n, unit)
        options = {"seconds": target(n, unit) - spent}
    assert spent < target(n, unit)
    fit(
        mode,
        n,
        seed,
        root,
        parent,
        LRS[mode],
        data=data,
        metadata=meta,
        batch_size=BATCH_SIZE,
        **options,
    )


def audit_flops(n, recipe, rows, parent, *, stage_size=None):
    initial = prefix_flops(parent)
    cap = target(n, "flops")
    budget = cap - initial
    assert recipe["estimator"] == flops.VERSION
    assert recipe["experiment"]["prefix_flops"] == initial
    assert recipe["experiment"]["target_flops"] == cap
    assert recipe["stage_target_flops"] == budget > 0
    totals = Counter()
    visits = spent = 0
    size = 3 * n if stage_size is None else stage_size

    def next_count():
        return flops.batch_count(
            budget - spent,
            spent,
            visits,
            recipe.get("min_visits", size),
            size - visits % size,
            BATCH_SIZE,
        )

    for row in rows:
        count = next_count()
        assert count == len(row["ids"]) > 0
        assert row["prompts"] == count * recipe["group"]
        assert row["lr"] == recipe["lr"] * (1 - 0.8 * min(spent / budget, 1.0))
        amounts = flops.estimate(recipe["mode"], row)
        assert amounts == row["flops"]
        visits += count
        totals.update(amounts)
        spent += sum(amounts.values())
        assert spent == row["cumulative_stage_flops"]
    assert spent == recipe["stage_flops"] and next_count() == 0
    return {
        "flops": initial + spent,
        "target_flops": cap,
        "prefix_flops": initial,
        "stage_flops": spent,
        "stage_breakdown": dict(totals),
        "estimator": flops.VERSION,
    }


def audit(seed, n, arm, expected, unit="flops"):
    root = path(seed, n, arm, unit)
    recipe = json.loads((root / "recipe.json").read_text())
    meta = recipe["experiment"]
    parent, spent, digest = prefix(seed, n, arm, expected)
    assert recipe["ids"] == meta["ids"] == expected
    assert recipe["base"] == STUDENT and recipe["seed"] == seed
    assert recipe["ad"] == parent and meta["prefix_sha256"] == digest
    assert recipe["mode"] == MODES[arm] and meta["arm"] == arm
    assert recipe["batch"] == BATCH_SIZE and recipe["lr"] == LRS[MODES[arm]]
    assert meta["fol_used"] == (3 * n if arm in regimes.FOL else 0)
    assert meta["verdicts_used"] == (3 * n if arm in regimes.VERDICT else 0)
    assert (
        meta.get("budget_unit", "seconds") == unit and meta["prefix_seconds"] == spent
    )
    rows = [json.loads(x) for x in (root / "train.jsonl").read_text().splitlines()]
    assert len(rows) == recipe["steps"]
    if unit == "flops":
        budget_info = audit_flops(n, recipe, rows, parent)
    else:
        assert meta["target_seconds"] == target(n, unit)
        assert recipe["stage_target_seconds"] == target(n, unit) - spent
        assert all(len(row["ids"]) == BATCH_SIZE for row in rows)
        budget_info = {"target_seconds": target(n, unit)}
    seen = [key for row in rows for key in row["ids"]]
    assert len(seen) >= len(expected) and recipe["epochs"] == len(seen) / len(expected)
    # Verify exactly which questions were attempted, including any partial last pass.
    data = [
        {"id": key, "dataset": SETS[i % len(SETS)]} for i, key in enumerate(expected)
    ]
    for epoch, start in enumerate(range(0, len(seen), len(expected))):
        order = [r["id"] for r in balanced_epoch(data, seed, epoch)]
        chunk = seen[start : start + len(expected)]
        assert chunk == order[: len(chunk)]
    costs = regimes.resources(root)
    costs.update(budget_info)
    return dict(
        n=n,
        arm=arm,
        method=regimes.METHODS[arm],
        **costs,
        budget_unit=unit,
        prefix_seconds=spent,
        prefix_sha256=digest,
        stage_passes=recipe["epochs"],
        stage_visits=len(seen),
        matched=matched(costs[unit], n, unit),
    )


def report(seed, budgets, unit="flops"):
    directory = work(seed, unit)
    dev_ids = [x["id"] for ds in SETS for x in dataset(ds, "dev", 32, "prompt")]
    assert len(set(dev_ids)) == 96
    out = []
    paired = {}
    previous = []
    frozen = regimes.work(seed) / "paired_budgets.json"
    ids = {}
    for n in budgets:
        expected = [x["id"] for x in prompts(n, seed, "prompt")]
        assert expected[: len(previous)] == previous
        assert len(set(expected)) == 3 * n and set(expected).isdisjoint(dev_ids)
        if frozen.exists():
            assert json.loads(frozen.read_text())[str(n)] == expected
        ids[str(n)] = previous = expected
        for arm in regimes.METHODS:
            root = path(seed, n, arm, unit)
            if not (root / "recipe.json").exists():
                continue
            rec = audit(seed, n, arm, expected, unit)
            if (root / "dev.metrics.json").exists():
                predictions = [
                    json.loads(s) for s in (root / "dev.jsonl").read_text().splitlines()
                ]
                assert sorted(x["id"] for x in predictions) == sorted(dev_ids)
                rec["dev"] = json.loads((root / "dev.metrics.json").read_text())
                correct = {x["id"] for x in predictions if x["prediction"] == x["y"]}
                assert (
                    abs(len(correct) / len(dev_ids) - rec["dev"]["macro_accuracy"])
                    < 1e-8
                )
                if rec["matched"]:
                    paired[n, arm] = correct
            out.append(rec)
    save(directory / "paired_budgets.json", ids)
    save(directory / "summary.json", out)
    deltas = contrasts(budgets, paired, len(dev_ids))
    save(directory / "paired_differences.json", deltas)
    save(directory / "comparison.md", table(seed, budgets, out, deltas, unit))
    return out


def contrasts(budgets, paired, size):
    results = []
    for n in budgets:
        for arm, reference in (
            ("sft_grpo", "sft"),
            ("sft_opd", "sft"),
            ("opd_verdict", "grpo"),
        ):
            if (n, arm) not in paired or (n, reference) not in paired:
                continue
            a, b = paired[n, arm], paired[n, reference]
            results.append(
                {
                    "problems": 3 * n,
                    "method": regimes.METHODS[arm],
                    "reference": "Continued SFT"
                    if reference == "sft"
                    else regimes.METHODS[reference],
                    "wins": len(a - b),
                    "losses": len(b - a),
                    "delta_pp": 100 * (len(a) - len(b)) / size,
                }
            )
    return results


def table(seed, budgets, rows, deltas=(), unit="flops"):
    lines = [
        "# Fixed data and estimated model FLOPs"
        if unit == "flops"
        else "# Fixed data and training time",
        "",
        f"Development only, seed {seed}. Each arm uses the same training questions within a budget. The three FOL arms all start with the same three SFT passes, charged in full. SFT continues supervised training. RL and OPD alone start from the base model.",
        "",
    ]
    if unit == "flops":
        lines += [
            "Model costs are in quadrillions of FLOPs (10¹⁵), including the shared prefix. The primary results accept totals within ±5%. GPU hours are elapsed training time on one device. Passes exclude the three initial SFT passes and count each group of four rollouts as one prompt visit. See summary.json for the breakdown and any excluded scores.",
            "",
            "| Problems | Method | Target | Actual | Initial SFT | GPU hours | Further passes | Updates total | Dev accuracy % | Formula match % | Status |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    else:
        lines += [
            "Times are seconds on one GPU including loading, rollouts, verification, optimization and teacher calls. Excludes evaluation and checkpoint writes. The acceptance window is ±5% of target. Scores for runs outside that window stay in summary.json and are excluded here. Passes count visits to all training prompts once, before expanding RL groups of four.",
            "",
            "| Problems | Method | Target | Actual | Initial SFT | Further passes | Updates total | Dev accuracy % | Formula match % | Status |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    index = {(r["n"], r["arm"]): r for r in rows}
    for n in budgets:
        for arm, label in regimes.METHODS.items():
            row = index.get((n, arm))
            if unit == "flops":
                goal = f"{target(n, unit) / 1e15:.2f}"
                cost = (
                    [
                        f"{row['flops'] / 1e15:.3f}",
                        f"{row['prefix_flops'] / 1e15:.3f}",
                        f"{row['seconds'] / 3600:.3f}",
                    ]
                    if row
                    else ["—"] * 3
                )
            else:
                goal = f"{target(n, unit):.0f}"
                cost = (
                    [f"{row['seconds']:.1f}", f"{row['prefix_seconds']:.1f}"]
                    if row
                    else ["—"] * 2
                )
            cells = ["—"] * 4 + ["Pending"]
            if row:
                cells[:2] = [f"{row['stage_passes']:.2f}", str(row["updates"])]
                if not row["matched"]:
                    cells[-1] = "Outside budget"
                elif "dev" in row:
                    d = row["dev"]
                    cells[2:] = [
                        f"{100 * d['macro_accuracy']:.1f}",
                        f"{100 * d['macro_structure']:.1f}",
                        "Matched",
                    ]
                else:
                    cells[-1] = "Awaiting score"
            lines.append(
                f"| {3 * n} | {label} | {goal} | " + " | ".join(cost + cells) + " |"
            )
    lines += [
        "",
        "Each score averages 32 held-out problems per dataset. The shared checkpoint itself is excluded from the comparisons. See summary.json for per-dataset results, rollout tokens, teacher tokens and mixed-reward groups.",
        "",
    ]
    if unit == "flops" and rows:
        lines += [
            "## Estimated cost by component",
            "",
            "All entries use 10¹⁵ FLOPs. Student updates include supervised continuation, GRPO updates or the student side of OPD. The old policy is evaluated only on groups with mixed rewards.",
            "",
            "| Problems | Method | Initial SFT | Rollouts | Old policy | Teacher | Student updates |",
            "|---:|---|---:|---:|---:|---:|---:|",
        ]
        for row in rows:
            costs = [row["prefix_flops"]] + [
                row["stage_breakdown"][k]
                for k in ("rollout", "old_policy", "teacher", "student_update")
            ]
            lines.append(
                f"| {row['unique_questions']} | {row['method']} | "
                + " | ".join(f"{c / 1e15:.3f}" for c in costs)
                + " |"
            )
        lines.append("")
    if deltas:
        lines += [
            "## Paired differences",
            "",
            "Wins and losses count held-out questions solved by exactly one method. Differences are percentage points in mean solver accuracy.",
            "",
            "| Problems | Method | Reference | Wins | Losses | Difference |",
            "|---:|---|---|---:|---:|---:|",
        ]
        for d in deltas:
            lines.append(
                f"| {d['problems']} | {d['method']} | {d['reference']} | {d['wins']} | {d['losses']} | {d['delta_pp']:+.2f} |"
            )
        lines.append("")
    return "\n".join(lines)


def run(seed, budgets, queue, latest_start, unit="flops"):
    assert budgets == sorted(set(budgets)) and all(n in (64, 256) for n in budgets)
    with exclusive(seed, queue, latest_start) as (check, invoke):
        # Refresh the legacy pilot warning after its older worker exits.
        legacy = regimes.work(seed) / "finished.json"
        if legacy.exists():
            regimes.report(seed, json.loads(legacy.read_text())["budgets"])
        report(seed, budgets, unit)
        for n in budgets:
            check()
            if not (regimes.path(seed, n, "sft") / "recipe.json").exists():
                invoke("supervision.regimes", "train", "sft", n)
            for arm in regimes.METHODS:
                check()
                root = path(seed, n, arm, unit)
                if not (root / "recipe.json").exists():
                    invoke("supervision.compute", "train", arm, n, "--unit", unit)
                report(seed, budgets, unit)
                if not (root / "dev.metrics.json").exists():
                    invoke("supervision.compute", "score", arm, n, "--unit", unit)
                results = report(seed, budgets, unit)
        assert len(results) == len(budgets) * len(regimes.METHODS)
        assert all("dev" in r for r in results)
        save(
            work(seed, unit) / "finished.json",
            {
                "seed": seed,
                "budgets": budgets,
                "unit": unit,
                "target_per_method": {str(3 * n): target(n, unit) for n in budgets},
                "finished": time.time(),
                "outside_budget": [
                    [r["n"], r["arm"]] for r in results if not r["matched"]
                ],
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "train", "score", "report"))
    parser.add_argument("arm", nargs="?", choices=regimes.METHODS)
    parser.add_argument("n", nargs="?", type=int, choices=(64, 256))
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--budgets", nargs="+", type=int, default=[64, 256])
    parser.add_argument("--unit", choices=("flops", "seconds"), default="flops")
    parser.add_argument("--queue", action="store_true")
    parser.add_argument("--latest-start", type=dt.datetime.fromisoformat)
    args = parser.parse_args()
    print(dt.datetime.now(), args, flush=True)
    if args.action == "run":
        run(args.seed, args.budgets, args.queue, args.latest_start, args.unit)
    elif args.action == "report":
        report(args.seed, args.budgets, args.unit)
    elif args.arm is None or args.n is None:
        parser.error("train and score need a method and a budget")
    elif args.action == "train":
        train(args.arm, args.n, args.seed, args.unit)
    else:
        evaluate(
            path(args.seed, args.n, args.arm, args.unit), "dev", 32, layout="schema"
        )
