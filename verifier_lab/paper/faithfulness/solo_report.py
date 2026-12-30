"""Paired development comparisons and a reader for all nine individual models."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from . import solo
from .binary import export_csv

ROOT = solo.ROOT
SIZES = solo.run.SIZES
NAMES = {"proverqa": "ProverQA", "proofwriter": "ProofWriter", "prontoqa": "ProntoQA"}
METRICS = ("correct", "faithful", "equivalent", "valid")
BLUE = "#1168ad"
ORANGE = "#af420c"
TEXT = "#152f46"
SUB = "#415e75"


def paired(delta, strata, rng, repeats=20000):
    sample = np.zeros(repeats, dtype=int)
    assert len(delta) == len(strata)
    for key in sorted(set(strata)):
        a = np.asarray([v for v, t in zip(delta, strata, strict=True) if key == t])
        # Exact multinomial resampling of the three possible paired differences.
        probs = np.bincount(a + 1, minlength=3) / len(a)
        ns = rng.multinomial(len(a), probs, size=repeats)
        sample += ns[:, 2] - ns[:, 0]
    lo, hi = np.quantile(100 * sample / len(delta), (0.025, 0.975))
    return {
        "gains": delta.count(1),
        "losses": delta.count(-1),
        "delta_pp": 100 * np.mean(delta),
        "low_pp": lo,
        "high_pp": hi,
    }


def contrasts(groups):
    rng = np.random.default_rng(73)
    for ds in NAMES:
        for a, b in ((32, 64), (64, 128), (32, 128)):
            before, after = groups[ds, a], groups[ds, b]
            assert len(before) == len(after) == 150
            assert list(before) == list(after)
            strata = [k.split(":")[1] if ds == "proverqa" else ds for k in before]
            for metric in METRICS:
                delta = [int(after[k][metric]) - int(before[k][metric]) for k in before]
                yield {
                    "dataset": ds,
                    "from": a,
                    "to": b,
                    "metric": metric,
                    **paired(delta, strata, rng),
                }


def matched_schedules(groups, prior):
    """Compare the earlier schedule to the new one at identical IDs and pool sizes."""
    old = {}
    for x in prior:
        old.setdefault((x["dataset"], int(x["train_n"])), {})[x["id"]] = x
    rng = np.random.default_rng(73)
    for ds in NAMES:
        for n in SIZES:
            a, b = old[ds, n], groups[ds, n]
            assert len(a) == len(b) == solo.run.DEV and list(a) == list(b)
            for k in a:
                for field in ("context", "statement", "verdict"):
                    assert a[k][field] == b[k][field]
                if n == 128:
                    assert a[k]["text"] == b[k]["text"]
                    assert a[k]["reading"] == b[k]["reading"]
            strata = [k.split(":")[1] if ds == "proverqa" else ds for k in a]
            for metric in METRICS:
                delta = [int(b[k][metric]) - int(a[k][metric]) for k in a]
                yield {
                    "dataset": ds,
                    "train_n": n,
                    "metric": metric,
                    "earlier": sum(int(t[metric]) for t in a.values()),
                    "fixed": sum(int(t[metric]) for t in b.values()),
                    **paired(delta, strata, rng),
                }


def training_counts():
    """Compute per-example online losses on full passes from the update logs."""
    fixed = solo.fixed_sft
    for ds in NAMES:
        for n in SIZES:
            audited = fixed.audit(ds, n)
            fixed.validate_output(ds, n, audited)
            d = fixed.path(ds, n)
            visits = 0
            steps = 0
            row = {"dataset": ds, "train_n": n}
            for stage in fixed.STAGES:
                log = solo.checks.lines(d / stage / "train.jsonl")
                values = [x["loss"] for x in log for _ in range(x["prompts"])]
                end = (len(values) // n) * n
                assert end >= n and len(values) == audited[stage]["visits"]
                visits += len(values)
                steps += len(log)
                row[stage + "_steps"] = len(log)
                row[stage + "_mean_batch"] = len(values) / len(log)
                row[stage + "_epochs"] = len(values) / n
                row[stage + "_first_pass"] = np.mean(values[:n])
                row[stage + "_last_full_pass"] = np.mean(values[end - n : end])
                row[stage + "_min_grad_norm"] = min(x["grad"] for x in log)
            yield {
                **row,
                "steps": steps,
                "visits": visits,
                "epochs": visits / n,
                "flops": audited["total_flops"],
                "deviation_pct": 100 * audited["deviation"],
            }


def draw(summary, root=ROOT):
    fixed = root == solo.fixed_sft.ROOT
    rows = {
        (r["dataset"], int(r["train_n"])): r for r in summary if r["subset"] == "all"
    }
    assert len(rows) == 9
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": TEXT,
            "axes.titlecolor": TEXT,
            "xtick.color": SUB,
            "ytick.color": SUB,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.top": False,
            "axes.spines.bottom": False,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(14, 6.6), sharey=True)
    fig.subplots_adjust(left=0.072, right=0.972, top=0.77, bottom=0.23, wspace=0.14)
    fig.text(
        0.04,
        0.912,
        "Gold FOL at fixed training compute"
        if fixed
        else "How much gold FOL does each dataset need?",
        fontsize=22,
        weight="bold",
    )
    fig.text(
        0.041,
        0.85,
        "Independent continued-SFT models   /   Qwen3-1.7B   /   150 development questions per dataset   /   Seed 73",
        fontsize=11.5,
        color=SUB,
    )
    styles = [
        ("correct", BLUE, "o", "Correct verdict"),
        ("faithful", ORANGE, "s", "Faithful translation"),
    ]
    fig.legend(
        [Line2D([], [], lw=2, marker=mark, c=c, ms=7) for _, c, mark, _ in styles],
        [label for *_, label in styles],
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.98, 0.96),
        loc="upper right",
        fontsize=11.5,
    )
    for i, ds in enumerate(NAMES):
        ax = axes[i]
        ax.set_xlim(-0.28, 2.28)
        ax.set_ylim(0, 111)
        ax.set_title(NAMES[ds], fontsize=14, weight="bold", pad=6, loc="left")
        ax.set_xticks(range(3), [str(n) for n in SIZES])
        ax.set_yticks(range(0, 101, 20), [str(x) + "%" for x in range(0, 101, 20)])
        ax.tick_params(length=0, labelsize=11, pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=1, color="#dce5ec")
        for j, (metric, c, mark, _) in enumerate(styles):
            vals = [100 * int(rows[ds, n][metric]) / 150 for n in SIZES]
            ax.plot(
                range(3),
                vals,
                c=c,
                marker=mark,
                ms=9 if j == 0 else 7,
                mec="white",
                lw=2.6,
            )
            for x, val in enumerate(vals):
                ax.annotate(
                    f"{val:.1f}%",
                    (x, val),
                    xytext=(0, 10 if j == 0 else -18),
                    textcoords="offset points",
                    ha="center",
                    weight="bold",
                    color=c,
                    fontsize=11,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4},
                )
    fig.text(
        0.52,
        0.126,
        "Unique gold translations used for training",
        ha="center",
        fontsize=12,
        weight="bold",
    )
    fig.text(
        0.04,
        0.044,
        "Each run targets 3.2 × 10¹⁵ model FLOPs. Smaller batches give 4× as many updates at 32 and 2× at 64, relative to 128."
        if fixed
        else "Each model receives 25 trillion estimated model FLOPs per training question. The same development questions are used at all three sizes.",
        fontsize=11,
        color=SUB,
    )
    for ext in ("png", "pdf"):
        fig.savefig(root / ("scaling." + ext), facecolor="white", dpi=165)
    plt.close(fig)


def generate(fixed=False):
    root = solo.fixed_sft.ROOT if fixed else ROOT
    assert (root / "finished.json").is_file()

    def sheet(name):
        with (root / name).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    summary = sheet("comparison.csv")
    rows = sheet("translations.csv")
    assert len(rows) == 9 * 150 and all(x["reading"] != "pending" for x in rows)
    groups = {}
    for x in rows:
        groups.setdefault((x["dataset"], int(x["train_n"])), {})[x["id"]] = x
    pairs = list(contrasts(groups))
    export_csv(root / "pairs.csv", pairs)
    if fixed:
        prior = solo.checks.sheet(ROOT / "translations.csv")
        export_csv(root / "schedules.csv", list(matched_schedules(groups, prior)))
        export_csv(root / "training.csv", list(training_counts()))
    draw(summary, root)
    source = {}
    for r in rows:
        q = {
            "id": r["id"],
            "dataset": r["dataset"],
            "context": r["context"],
            "statement": r["statement"],
            "verdict": r["verdict"],
            "reference": solo.checks.fol(solo.sources(r["dataset"])[r["id"]]),
        }
        record = source.setdefault(r["id"], {"question": q, "predictions": {}})
        assert q == record["question"]
        record["predictions"][r["train_n"]] = {
            k: r[k]
            for k in [
                "text",
                "prediction",
                "reading",
                "reading_note",
                "method",
                "equivalent",
                "correct",
                "z3_reason",
            ]
        }
    assert len(source) == 450 and all(
        len(k["predictions"]) == 3 for k in source.values()
    )
    data = json.dumps(list(source.values()), ensure_ascii=False).replace("<", "\\u003c")
    template = Path(__file__).with_suffix(".html").read_text()
    assert template.count("__DATA__") == 1
    budget = (
        "Each run targets 3.2 × 10¹⁵ model FLOPs. The 32- and 64-example runs use smaller batches for 4× and 2× as many optimizer updates, respectively, as the 128-example run."
        if fixed
        else "Each model uses the same estimated FLOPs per training question."
    )
    assert template.count("__BUDGET__") == 1
    (root / "review.html").write_text(
        template.replace("__BUDGET__", budget).replace("__DATA__", data)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed", action="store_true")
    generate(parser.parse_args().fixed)
