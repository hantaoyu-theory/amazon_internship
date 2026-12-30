"""Compare greedy ProverQA development verdicts at saved fixed-budget checkpoints."""

import argparse
import csv
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from safetensors import safe_open

from supervision import substitution as ex
from supervision import train
from supervision.substitution_checkpoints import validate_checkpoint
from supervision.substitution_fixed_sft import GRID, PARTS, ROOT, folder

from .binary import export_csv
from .substitution_accuracy_plot import render
from .substitution_audit import verify
from .substitution_diagnostics import echoed


def collect(audit=True):
    dev = ex.pilot.dev()
    labels = ex.lines(Path("data/proverqa_expanded_v1/dev/verdicts.jsonl"))
    assert set(ex.ids(dev)) == set(ex.ids(labels))
    assert len(labels) == len(set(ex.ids(dev))) == len(dev) == 150
    dev_digest = ex.digest(dev)
    labels_by_id = {r["id"]: r["verdict"] for r in labels}
    endpoints = {}
    if (ROOT / "summary.csv").exists():
        with (ROOT / "summary.csv").open(encoding="utf-8-sig") as src:
            for r in csv.DictReader(src):
                endpoints[int(r["seed"]), int(r["m"]), int(r["x"])] = int(r["correct"])

    @lru_cache(None)
    def score(path):
        meta = ex.read(path / "evaluation.json")
        assert meta == {
            "outputs": ex.sha(path / "dev.jsonl"),
            "dev": dev_digest,
            "adapter": ex.sha(path / ex.AD),
        }
        assert meta["adapter"] == ex.read(path / "done.json")["adapter"]
        rows = ex.lines(path / "dev.jsonl")
        assert ex.ids(rows) == ex.ids(dev)
        if audit:
            for r in rows:
                verify(r["id"], r["text"], r["prediction"])
        pred = Counter(r["prediction"] for r in rows)
        assert set(pred) <= {"True", "False", "Unknown", "Invalid", "Inconsistent"}
        right = {r["id"] for r in rows if r["prediction"] == labels_by_id[r["id"]]}
        return right, {
            "correct": len(right),
            "total": len(rows),
            "accuracy_pct": 100 * len(right) / len(rows),
            "invalid": pred["Invalid"],
            "inconsistent": pred["Inconsistent"],
            "true": pred["True"],
            "false": pred["False"],
            "unknown": pred["Unknown"],
            "at_token_limit": sum(r["tokens"] == train.LIMIT for r in rows),
            "query_copied": sum(echoed(r)[1] for r in rows),
            "path": str(path),
            "adapter": meta["adapter"],
            "outputs": meta["outputs"],
        }

    base = ROOT / "base"
    if (base / "evaluation.json").is_file():
        with safe_open(base / ex.AD, framework="pt", device="cpu") as f:
            names = [k for k in f.keys() if ".lora_B." in k]  # noqa: SIM118
            assert len(names) == 196 and all(
                not f.get_tensor(k).count_nonzero() for k in names
            )
    points = []
    for seed in ex.SEEDS:
        for m in ex.GOLD:
            start = folder(seed, m)
            for ep in sorted(start.parent.glob("*/evaluation.json")):
                run = ep.parent
                x = 0 if run == start else int(run.name[1:])
                initial = start if x else base
                if x:
                    assert ex.read(run / "plan.json")["start"] == ex.sha(start / ex.AD)
                log = ex.lines(run / "train.jsonl")
                done = ex.read(run / "done.json")
                assert done["train"] == ex.sha(run / "train.jsonl")
                total = done["stage_flops"]
                assert log[-1]["cumulative_stage_flops"] == total
                stages = []
                if (initial / "evaluation.json").is_file():
                    stages.append(("start", initial, 0, 0))
                for i, part in enumerate(PARTS, 1):
                    p = run / part
                    if (p / "evaluation.json").is_file():
                        cp = validate_checkpoint(p)
                        assert abs(cp["stage_flops"] / total - i / 4) < 0.04
                        stages.append((part, p, cp["step"], cp["stage_flops"]))
                stages.append(("end", run, len(log), total))
                last = -1
                previous = None
                for part, p, step, spent in stages:
                    assert spent > last
                    last = spent
                    right, stats = score(p)
                    if part == "end" and (seed, m, x) in endpoints:
                        assert stats["correct"] == endpoints[seed, m, x]
                    seen = [q for r in log[:step] for q in r["ids"]]
                    assert len(set(seen)) == min(x or m, len(seen))
                    points.append(
                        {
                            "seed": seed,
                            "m": m,
                            "x": x,
                            "stage": "GRPO" if x else "SFT",
                            "checkpoint": part,
                            "fraction": spent / total,
                            "stage_flops": spent,
                            "final_stage_flops": total,
                            "batches": step,
                            "updates": sum(r["updates"] for r in log[:step]),
                            "visits": len(seen),
                            "distinct_in_stage": len(set(seen)),
                            "gained": len(right - previous)
                            if previous is not None
                            else "",
                            "lost": len(previous - right)
                            if previous is not None
                            else "",
                            **stats,
                        }
                    )
                    previous = right
    return sorted(points, key=lambda r: (r["seed"], r["m"], r["x"], r["fraction"]))


def report(curves):
    lines = [
        "# ProverQA development accuracy during post-training",
        "",
        "[GRPO curves](accuracy_curves.png) · [SFT curves](accuracy_sft.png) · [All measured checkpoints](accuracy_points.csv) · [Endpoint faithfulness](PROGRESS.md)",
        "",
        "Values count correct solver verdicts out of **150**. Each model greedily translates the same questions. An invalid or inconsistent formula earns zero. For SFT, the starting score comes from the frozen base model. For GRPO, the starting score comes from the corresponding SFT endpoint. Percentages refer to estimated compute within the current stage. The recorded fractions can differ slightly from the column headings.",
        "",
        "The label count gives the available pool size. The **Seen** column counts distinct questions actually presented by the halfway checkpoint in the current stage. An empty cell marked with a dash has no evaluation. Intermediate scores are diagnostic and have no effect on the final checkpoint.",
    ]
    for seed in ex.SEEDS:
        for extra in [False, True]:
            keys = [
                k for k in curves if k[0] == seed and (k[2] not in (0, *GRID)) == extra
            ]
            if not keys:
                continue
            title = (
                "Exploratory label budgets"
                if extra
                else "Main grid"
                if seed == 73
                else "Repeat"
            )
            fig = (
                "accuracy_followup"
                if extra
                else "accuracy_curves"
                if seed == 73
                else "accuracy_repeats"
            )
            names = ["start", "half", "end"]
            if any(r["checkpoint"] == "quarter" for k in keys for r in curves[k]):
                names = ["start", *PARTS, "end"]
            headings = [
                "Gold",
                "Verdicts",
                "Stage",
                *(f"{i / (len(names) - 1):.0%}" for i in range(len(names))),
                "Seen at half",
                "End − half",
            ]
            lines.extend(
                [
                    "",
                    f"## {title} on seed {seed}",
                    "",
                    f"[Figure]({fig}.png) · [PDF]({fig}.pdf)",
                    "",
                    "| " + " | ".join(headings) + " |",
                    "|" + "---:|" * len(headings),
                ]
            )
            for key in sorted(keys, key=lambda k: (k[2] != 0, k[1], k[2])):
                _, m, x = key
                points = {r["checkpoint"]: r for r in curves[key]}
                half = points.get("half")
                parts = [
                    str(m),
                    f"{x:,}",
                    "GRPO" if x else "SFT",
                    *(str(points[t]["correct"]) if t in points else "—" for t in names),
                    f"{half['distinct_in_stage']:,}" if half else "—",
                    f"{points['end']['correct'] - half['correct']:+d}" if half else "—",
                ]
                lines.append("| " + " | ".join(parts) + " |")
    lines.extend(
        [
            "",
            "The CSV also includes the exact compute fraction, visits, optimizer updates, question-level gains and losses relative to the preceding recorded point, invalid and inconsistent counts, token-limit hits, and parseable outputs with a copy of the query among the premises.",
            "",
        ]
    )
    (ROOT / "ACCURACY.md").write_text(chr(10).join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use cached solver verdicts during generation",
    )
    args = parser.parse_args()
    rows = collect(audit=not args.quick)
    export_csv(ROOT / "accuracy_points.csv", rows)
    curves = defaultdict(list)
    for r in rows:
        curves[r["seed"], r["m"], r["x"]].append(r)
    print(len(curves), "runs,", len({r["path"] for r in rows}), "distinct evaluations")
    for k, group in curves.items():
        print(*k, " ".join(f"{r['checkpoint']}={r['correct']}" for r in group))
    render(curves)
    report(curves)


if __name__ == "__main__":
    main()
