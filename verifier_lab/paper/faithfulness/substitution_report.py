"""Paired comparisons, first observed crossings and adaptive follow-up budgets."""

import csv
import itertools
from collections import Counter, defaultdict

import numpy as np

from supervision import substitution as ex

from .binary import export_csv
from .substitution_paths import FIXED, ROOT, folder

DEV = 150
MAIN = 73
GRID = (0, 256, 512, 1024, 2048)
METRICS = ("correct", "faithful", "both")


def observations():
    result = defaultdict(list)
    with (ROOT / "translations.csv").open(encoding="utf-8-sig", newline="") as f:
        for record in csv.DictReader(f):
            r = dict(record)
            for k in (
                "seed",
                "m",
                "x",
                "visits",
                "position",
                "aligned",
                "correct",
                "tokens",
            ):
                r[k] = int(r[k])
            r["faithful"] = int(r["reading"] == "faithful")
            r["both"] = r["correct"] * r["faithful"]
            result[r["seed"], r["m"], r["arm"]].append(r)
    return dict(
        sorted(
            result.items(), key=lambda u: (u[0][:2], u[0][2] == "repeat", u[1][0]["x"])
        )
    )


def summarize(k, rows):
    assert len(rows) == DEV and len(set(ex.ids(rows))) == DEV
    seed, m, arm = k
    path = folder(*k)
    logs = ex.lines(path / "train.jsonl")
    done = ex.read(path / "done.json")
    sft = ex.read(folder(seed, m) / "done.json")
    supervised = ex.lines(folder(seed, m) / "train.jsonl")
    sft_visits = sum(len(r["ids"]) for r in supervised)
    counts = Counter(r["reading"] for r in rows)
    assert sum(r["aligned"] for r in rows) == 140
    sft_stage = arm == "sft"
    core = {
        k1: sum(u[k1] for u in rows)
        if k1 == "correct" or not counts["pending"]
        else None
        for k1 in METRICS
    }
    sensitivity = {
        "aligned_" + k1: sum(u[k1] for u in rows if u["aligned"])
        if core[k1] is not None
        else None
        for k1 in METRICS
    }
    return dict(
        seed=seed,
        m=m,
        arm=arm,
        x=rows[0]["x"],
        visits=rows[0]["visits"],
        total=DEV,
        **core,
        qualified=counts["qualified"] if not counts["pending"] else None,
        error=counts["error"] if not counts["pending"] else None,
        pending=counts["pending"],
        invalid=sum(r["prediction"] == "Invalid" for r in rows),
        inconsistent=sum(r["prediction"] == "Inconsistent" for r in rows),
        **sensitivity,
        sft_visits=sft_visits,
        sft_steps=len(supervised),
        sft_passes=sft_visits / m,
        sft_flops=sft["stage_flops"],
        grpo_passes=0 if sft_stage else rows[0]["visits"] / rows[0]["x"],
        rollout_flops=sum(r["flops"]["rollout"] for r in logs),
        grpo_update_flops=0
        if sft_stage
        else sum(r["flops"]["student_update"] for r in logs),
        grpo_flops=0 if sft_stage else done["stage_flops"],
        mixed=sum(r.get("variable_groups", 0) for r in logs),
        grpo_batches=0 if sft_stage else len(logs),
        grpo_updates=0 if sft_stage else done["updates"],
    )


def matches(r, target):
    return r["correct"] >= target["correct"] and r["faithful"] >= target["faithful"]


def threshold(rows, target, metric):
    hits = [
        r["x"]
        for r in rows
        if (matches(r, target) if metric == "joint" else r[metric] >= target[metric])
    ]
    return hits[0] if hits else None


def thresholds(table):
    sizes = sorted({m for s, m, a in table if s == MAIN and a == "sft"})
    for m, n in itertools.combinations(sizes, 2):
        target = table[MAIN, n, "sft"]
        curve = sorted(
            (
                v
                for (s, b, a), v in table.items()
                if s == MAIN and b == m and a != "repeat" and not v["pending"]
            ),
            key=lambda v: v["x"],
        )
        if not curve or target["pending"]:
            continue
        first = {
            f"first_{k}": threshold(curve, target, k)
            for k in ["correct", "faithful", "joint", "both"]
        }
        hit = first["first_joint"]
        ok = [r["x"] for r in curve if matches(r, target)]
        yield dict(
            m=m,
            n=n,
            correct_target=target["correct"],
            faithful_target=target["faithful"],
            **first,
            prior_tested=max(
                (r["x"] for r in curve if hit is not None and r["x"] < hit),
                default=None,
            ),
            verdicts_per_omitted_fol=None if hit is None else hit / (n - m),
            later_miss=int(any(r["x"] > hit and r["x"] not in ok for r in curve))
            if ok
            else None,
            tested=" ".join(str(r["x"]) for r in curve),
            joint_hits=" ".join(map(str, ok)),
        )


def adaptive(table):
    """Use only the original grid through 2,048. Never recurse on midpoints."""
    suggested = defaultdict(set)
    for m in ex.GOLD[:-1]:
        curve = [
            r
            for (s, b, a), r in table.items()
            if s == MAIN
            and b == m
            and a != "repeat"
            and r["x"] in GRID
            and not r["pending"]
        ]
        curve.sort(key=lambda r: r["x"])
        for n in ex.GOLD:
            if n <= m or (MAIN, n, "sft") not in table:
                continue
            target = table[MAIN, n, "sft"]
            if target["pending"]:
                continue
            for metric in ("correct", "faithful", "joint"):
                for prev, here in itertools.pairwise(curve):
                    if here["x"] not in GRID:
                        continue
                    prefix = [r for r in curve if r["x"] <= here["x"]]
                    if [r["x"] for r in prefix] != [x for x in GRID if x <= here["x"]]:
                        continue
                    if threshold(prefix, target, metric) == here["x"]:
                        new = (prev["x"] + here["x"]) // 2
                        suggested[m, new].add(f"{metric} n={n}")
    return [
        {
            "job": f"{m}.v{x}",
            "reasons": sorted(reasons),
            "complete": (MAIN, m, f"v{x}") in table,
        }
        for (m, x), reasons in sorted(suggested.items())
    ]


def diffs(groups):
    """Fixed-seed paired intervals conditional on these trained models."""
    seen = set()
    pairs = []
    for s, m, a in groups:
        if a == "sft":
            if FIXED:
                for n in ex.GOLD:
                    if n < m:
                        pairs.append(((m, a), (n, "sft")))
            continue
        for n in ex.GOLD:
            if n >= m:
                pairs.append(((m, a), (n, "sft")))
        if FIXED:
            # Within each starting checkpoint, compare unique verdict budgets directly.
            for x in GRID[1:]:
                if int(a[1:]) > x:
                    pairs.append(((m, a), (m, f"v{x}")))
        if a == "repeat":
            pairs.append(((m, "v1024"), (m, "repeat")))
    rng = np.random.default_rng(237)
    a0 = next(iter(groups.values()))
    draws = []
    for level in ("easy", "medium", "hard"):
        indices = [
            i for i, r in enumerate(a0) if r["id"].startswith(f"proverqa:{level}:")
        ]
        assert len(indices) == 50
        draws.append(rng.choice(indices, (10000, len(indices))))
    resample = np.concatenate(draws, axis=1)
    for case, control in pairs:
        if (case, control) in seen:
            continue
        seen.add((case, control))
        seeds = [
            s
            for s in ex.SEEDS
            if (s, *case) in groups
            and (s, *control) in groups
            and all(
                r["reading"] != "pending"
                for r in groups[s, *case] + groups[s, *control]
            )
        ]
        if not seeds:
            continue
        for attr in METRICS:
            vectors = []
            for s in seeds:
                a, b = groups[s, *case], groups[s, *control]
                assert ex.ids(a) == ex.ids(b) == ex.ids(a0)
                vectors.append([x[attr] - y[attr] for x, y in zip(a, b, strict=True)])
            values = np.asarray(vectors)
            avg = values.mean(axis=0)
            samples = 100 * avg[resample].mean(axis=1)
            lo, hi = np.quantile(samples, [0.025, 0.975])
            yield {
                "m": case[0],
                "arm": case[1],
                "comparator_m": control[0],
                "comparator_arm": control[1],
                "metric": attr,
                "seeds": " ".join(map(str, seeds)),
                "wins_by_seed": " ".join(map(str, (values > 0).sum(axis=1))),
                "losses_by_seed": " ".join(map(str, (values < 0).sum(axis=1))),
                "delta_counts": " ".join(map(str, values.sum(axis=1))),
                "mean_delta_pp": round(100 * avg.mean(), 3),
                "conditional_lo": round(lo, 3),
                "conditional_hi": round(hi, 3),
            }


def confirmations(table):
    """Compare continuations to the SFT targets available on all three seeds."""
    for m, x in itertools.product(ex.GOLD[:-1], GRID[1:]):
        for n in ex.GOLD:
            if n < m:
                continue
            rows = []
            for seed in ex.SEEDS:
                run = table.get((seed, m, f"v{x}"))
                target = table.get((seed, n, "sft"))
                if not run or not target or run["pending"] or target["pending"]:
                    break
                rows.append((run, target))
            if len(rows) < len(ex.SEEDS):
                continue
            out = {
                "m": m,
                "x": x,
                "n": n,
                "seeds": " ".join(map(str, ex.SEEDS)),
                "joint_hits": sum(matches(a, b) for a, b in rows),
            }
            for metric in METRICS:
                steps = [a[metric] - b[metric] for a, b in rows]
                out[f"{metric}_delta_counts"] = " ".join(map(str, steps))
                out[f"{metric}_delta_pp"] = round(100 * sum(steps) / len(rows) / DEV, 3)
                out[f"{metric}_hits"] = sum(d >= 0 for d in steps)
            yield out


def markdown(table, cross, repeats):
    protocol = "SUBSTITUTION_FIXED.md" if FIXED else "SUBSTITUTION.md"
    downloads = [
        ("All generations", "translations.csv"),
        ("Training audit", "training.csv"),
        ("Crossings", "crossings.csv"),
        ("Paired differences", "paired.csv"),
    ]
    if FIXED:
        downloads = [
            ("How faithfulness is scored", "../../paper/curves/faithfulness_512.md"),
            ("128-gold accuracy comparison", "accuracy_128.png"),
            ("128-gold faithfulness comparison", "faithfulness_128.png"),
            ("256-gold accuracy comparison", "accuracy_256.png"),
            ("256-gold faithfulness comparison", "faithfulness_256.png"),
            ("512-gold accuracy comparison", "accuracy_512.png"),
            ("512-gold faithfulness comparison", "faithfulness_512.png"),
            ("Two-stage scores", "stages_points.csv"),
            ("Two-stage judgments", "stages_translations.csv"),
            ("Seed 293 accuracy", "accuracy_seed293.png"),
            ("Seed 293 faithfulness", "faithfulness_seed293.png"),
            ("Seed 293 checkpoint scores", "quarters_points.csv"),
            ("Seed 293 judgments", "quarters_translations.csv"),
            ("Catch-up curves", "catchup.png"),
            ("Differences from pure SFT", "catchup_gaps.png"),
            ("Catch-up across seeds", "catchup_repeats.png"),
            ("Additional label budgets", "catchup_extra.png"),
            ("All baseline comparisons", "catchup.csv"),
            ("Endpoint plot", "curves.png"),
            ("PDF", "curves.pdf"),
            ("21 main runs", "initial_summary.csv"),
            ("Compare translations", "review.html"),
            ("Intermediate scores", "ACCURACY.md"),
            ("GRPO accuracy", "accuracy_curves.png"),
            ("SFT accuracy", "accuracy_sft.png"),
            ("Accuracy across seeds", "accuracy_repeats.png"),
            ("Extra label budgets", "accuracy_followup.png"),
            ("All accuracy points", "accuracy_points.csv"),
            ("Halfway faithfulness checks", "half.csv"),
            ("GRPO by compute decile", "training_windows.csv"),
            ("Copied queries", "query_copy.csv"),
            ("Changes from SFT", "transitions.csv"),
            ("Universal rules", "universal_scope.csv"),
            ("Explicit overlap", "or_both.csv"),
            ("Original grid crossings", "grid_crossings.csv"),
            ("Three-seed comparisons", "confirmations.csv"),
            *downloads,
        ]
    links = [
        f"[{label}]({file})" for label, file in downloads if (ROOT / file).is_file()
    ]
    links.append(f"[Protocol](../../supervision/{protocol})")
    lines = [
        "# ProverQA at fixed SFT and GRPO compute"
        if FIXED
        else "# ProverQA one-pass pilot",
        "",
        (
            "C is 3.316 and R is 36 in units of 10¹⁵ estimated model FLOPs. SFT alone uses C. Every positive verdict budget uses C + R. Passes equal total visits divided by unique questions. Scores are counts out of 150."
            if FIXED
            else "**Superseded pilot.** Both the training cost and number of labels changed. See the [fixed-compute study](../substitution_fixed/PROGRESS.md) for the controlled comparison."
        ),
        "",
        "Each policy translates the same 150 English development questions. Correct compares the raw solver verdict with the source. Faithful requires every English assertion and the query to survive. The Both column counts questions meeting both conditions. A dash means scoring is pending.",
        "",
        " · ".join(links),
        "",
    ]
    sections = []
    for seed in ex.SEEDS:
        rows = [
            d
            for (s, _, _), d in table.items()
            if s == seed and (not FIXED or d["x"] in GRID)
        ]
        name = f"Seed {seed}"
        if FIXED:
            name = (
                "Main experiment on seed 73"
                if seed == MAIN
                else f"Repeats on seed {seed}"
            )
        sections.append((name, rows))
    if FIXED:
        mids = [d for (s, _, _), d in table.items() if s == MAIN and d["x"] not in GRID]
        sections.append(("Exploratory midpoints on seed 73", mids))
        original = sections[0][1]
        extra_seeds = [r for _, rows in sections[1:-1] for r in rows]
        count = (
            0
            if len(original) != 21 or any(r["pending"] for r in original)
            else len(adaptive(table))
        )
        lines.extend(
            [
                "| Experiment | Planned | Evaluated | Reviewed |",
                "|---|---:|---:|---:|",
                f"| Main grid | 21 | {len(original)} | {sum(not r['pending'] for r in original)} |",
                f"| Repeats on two other seeds | 18 | {len(extra_seeds)} | {sum(not r['pending'] for r in extra_seeds)} |",
                f"| Exploratory midpoints | {count or 'TBD'} | {len(mids)} | {sum(not r['pending'] for r in mids)} |",
                "",
                "The main grid has five SFT baselines and 16 GRPO continuations. Each additional seed repeats four baselines and five selected continuations. The midpoint rule chooses extra verdict counts only after the original scores are available. Halfway checkpoint evaluations are separate from these run counts.",
                "",
            ]
        )
    for name, rows in sections:
        if not rows:
            continue
        lines += [
            f"## {name}",
            "",
            "| Gold FOL | New verdicts | GRPO visits | Correct | Faithful | Both | Qualified | Error | Pending |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in rows:
            values = [
                r[k]
                for k in (
                    "m",
                    "x",
                    "visits",
                    "correct",
                    "faithful",
                    "both",
                    "qualified",
                    "error",
                    "pending",
                )
            ]
            lines.append(
                "| " + " | ".join("—" if v is None else str(v) for v in values) + " |"
            )
        lines.append("")
        if FIXED:
            lines.extend(
                [
                    "### Measured compute",
                    "",
                    "| Gold | Verdicts | SFT steps | SFT passes | C | GRPO batches | GRPO updates | GRPO passes | R |",
                    "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for r in rows:
                lines.append(
                    f"| {r['m']} | {r['x']} | {r['sft_steps']} | {r['sft_passes']:.2f} | {r['sft_flops'] / 1e15:.4f} | {r['grpo_batches']} | {r['grpo_updates']} | {r['grpo_passes']:.2f} | {r['grpo_flops'] / 1e15:.3f} |"
                )
            lines.append("")
    if repeats:
        lines += [
            "## Comparisons available for all three seeds",
            "",
            "Deltas are the mean score changes in percentage points from SFT on the target number of translations. Hits count seeds that reach or exceed the target on the same seed. Simultaneous hits require both marginal scores to reach the target on that seed. The data draw and training randomness vary together.",
            "",
            "| Gold FOL | Verdicts | SFT target | Δ accuracy | Δ faithfulness | Accuracy hits | Faithfulness hits | Simultaneous hits |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in repeats:
            lines.append(
                f"| {r['m']} | {r['x']} | {r['n']} | {r['correct_delta_pp']:+.1f} | {r['faithful_delta_pp']:+.1f} | {r['correct_hits']}/3 | {r['faithful_hits']}/3 | {r['joint_hits']}/3 |"
            )
        lines.append("")
    lines += [
        "## First observed match on the reviewed seed 73 grid",
        "",
        "A simultaneous match requires a single checkpoint to reach both marginal baseline counts. A zero indicates that the smaller SFT baseline already clears the target. A blank result indicates no hit among reviewed budgets. The grid is adaptive and measured performance can fall after a hit.",
        "",
        "| Start | Target | Correct | Faithful | Simultaneous | Largest reviewed |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in cross:
        values = [
            r[k] for k in ("m", "n", "first_correct", "first_faithful", "first_joint")
        ] + [r["tested"].split()[-1]]
        lines.append(
            "| " + " | ".join(" " if v is None else str(v) for v in values) + " |"
        )
    ex.save(ROOT / "PROGRESS.md", "\n".join(lines) + "\n")


def build():
    groups = observations()
    table = {k: summarize(k, v) for k, v in groups.items()}
    cross = list(thresholds(table))
    pairs = list(diffs(groups))
    export_csv(ROOT / "summary.csv", list(table.values()))
    if cross:
        export_csv(ROOT / "crossings.csv", cross)
    if pairs:
        export_csv(ROOT / "paired.csv", pairs)
    repeats = []
    if FIXED:
        initial = {k: v for k, v in table.items() if v["x"] in GRID}
        # Recreate the baseline table on a clean run after all 21 primary reviews.
        primary = [v for v in initial.values() if v["seed"] == MAIN]
        snapshot = ROOT / "initial_summary.csv"
        if (
            len(primary) == 21
            and not any(v["pending"] for v in primary)
            and not snapshot.exists()
        ):
            export_csv(snapshot, primary)
        static_cross = list(thresholds(initial))
        if static_cross:
            export_csv(ROOT / "grid_crossings.csv", static_cross)
        repeats = list(confirmations(initial))
        if repeats:
            export_csv(ROOT / "confirmations.csv", repeats)
    markdown(table, cross, repeats)
    requests = adaptive(table)
    ex.save(ROOT / "followup.json", requests)
    print(
        "Evaluations",
        len(table),
        "unreviewed instances",
        sum(r["pending"] for r in table.values()),
        "follow-up",
        requests,
    )
    return groups, table, cross


if __name__ == "__main__":
    build()
