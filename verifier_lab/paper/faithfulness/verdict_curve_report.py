"""Joint and separate empirical thresholds for ProverQA outcome supervision."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

from .prover_curve_report import COLORS, INK, MARKERS, TEXT
from .solo_report import paired
from .verdict_curve import DS, REFERENCE, ROOT, checks, exp, export_csv, report, solo
from .verdict_curve_scope import summarize

BUDGETS = (0, *exp.BUDGETS)
METRICS = {"correct": "Verdict accuracy", "faithful": "Strict faithfulness"}


def compare(rows):
    """First observed grid points. No interpolation or monotone fit."""
    target = next(x for x in rows if (x["train_n"], x["verdicts"]) == REFERENCE)
    assert not target["unread"]
    for n in exp.GOLD:
        full = sorted(
            (x for x in rows if x["train_n"] == n and not x["unread"]),
            key=lambda x: x["verdicts"],
        )
        for metric in (*METRICS, "both"):
            fields = tuple(METRICS) if metric == "both" else (metric,)
            first = next(
                (
                    r["verdicts"]
                    for r in full
                    if all(r[field] >= target[field] for field in fields)
                ),
                None,
            )
            yield {
                "train_n": n,
                "metric": metric,
                "first_observed": first if first is not None else "",
                "missing_formalizations": REFERENCE[0] - n,
                "verdicts_per_missing_example": first / (REFERENCE[0] - n)
                if first is not None
                else "",
                "largest_reviewed": full[-1]["verdicts"],
                "complete": int(len(full) == len(BUDGETS)),
            }


def contrasts(groups):
    rng = np.random.default_rng(exp.SEED)
    for key in sorted(groups):
        n, k = key
        if key == REFERENCE:
            continue
        for base in ([(n, 0)] if k else []) + [REFERENCE]:
            before, after = groups[base], groups[key]
            assert exp.ids(before) == exp.ids(after)
            strata = [r["id"].split(":")[1] for r in before]
            for metric in ("correct", "faithful", "valid", "equivalent"):
                delta = [
                    b[metric] - a[metric] for a, b in zip(before, after, strict=True)
                ]
                yield dict(
                    train_n=n,
                    verdicts=k,
                    baseline_n=base[0],
                    baseline_verdicts=0,
                    metric=metric,
                    changed_texts=sum(
                        b["text"] != a["text"]
                        for a, b in zip(before, after, strict=True)
                    ),
                    **paired(delta, strata, rng),
                )


def slices(groups):
    audit = exp.bank.lines(exp.bank.ROOT / "dev/audit.jsonl")
    approved = {
        r["id"]
        for r in audit
        if r["prediction"] in solo.VALID and "verdict_disagreement" not in r["flags"]
    }
    assert len(approved) == 140
    for key, g in sorted(groups.items()):
        for name in ("easy", "medium", "hard", "agreed", "disputed"):
            if name in ("agreed", "disputed"):
                subset = [x for x in g if (x["id"] in approved) == (name == "agreed")]
            else:
                subset = [x for x in g if x["id"].split(":")[1] == name]
            yield dict(
                train_n=key[0], verdicts=key[1], subset=name, **solo.count(subset)
            )


def outcomes(groups):
    """Retain every failure in the denominator of its source class."""
    for (n, k), rows in sorted(groups.items()):
        for y in ("True", "False", "Unknown"):
            selected = [r for r in rows if r["verdict"] == y]
            counts = solo.count(selected)
            predicted = {
                "pred_" + label.lower(): sum(r["prediction"] == label for r in selected)
                for label in ("True", "False", "Unknown")
            }
            assert sum(predicted.values()) == counts["valid"]
            assert (
                len(selected)
                == counts["valid"] + counts["invalid"] + counts["inconsistent"]
            )
            assert counts["correct"] == predicted["pred_" + y.lower()]
            yield dict(train_n=n, verdicts=k, label=y, **counts, **predicted)


def plot(summary):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.35))
    fig.subplots_adjust(left=0.078, right=0.966, top=0.72, bottom=0.235, wspace=0.23)
    fig.text(
        0.035,
        0.905,
        "Can extra verdicts make up for fewer FOL demonstrations?",
        size=18,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.035,
        0.822,
        "ProverQA    /    Same 150 development questions",
        size=11,
        color=TEXT,
    )
    handles = [
        Line2D(
            [],
            [],
            color=COLORS[n],
            marker=MARKERS[n],
            ms=7,
            lw=2.1,
            markeredgecolor="white",
            label=f"{n} gold",
        )
        for n in exp.GOLD
    ]
    handles.append(
        Line2D(
            [], [], color=COLORS[128], lw=2, linestyle="--", label="128 gold, SFT only"
        )
    )
    fig.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.976, 0.882),
        ncol=3,
        frameon=False,
        fontsize=10,
        columnspacing=1.7,
        labelcolor=INK,
    )
    lookup = {(x["train_n"], x["verdicts"]): x for x in summary}
    for ax, (metric, label) in zip(axes, METRICS.items(), strict=True):
        ax.set_title(
            label, loc="left", color=INK, fontweight="bold", pad=11, fontsize=13
        )
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dae5ee")
        target = 100 * lookup[REFERENCE][metric] / 150
        vals = [100 * x[metric] / 150 for x in summary if x[metric] != ""]
        ax.set_ylim(
            min(vals) - max(2, (max(vals) - min(vals)) * 0.13),
            max(vals) + max(2, (max(vals) - min(vals)) * 0.13),
        )
        ax.axhline(target, color=COLORS[128], alpha=0.9, ls="--", lw=1.9)
        ax.text(
            2.08,
            target,
            f"{lookup[REFERENCE][metric]}/150   {target:.1f}%",
            ha="center",
            va="center",
            color=COLORS[128],
            fontsize=9.5,
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 2.0},
        )
        for n in exp.GOLD:
            yy = [
                100 * lookup[n, k][metric] / 150
                if (n, k) in lookup and lookup[n, k][metric] != ""
                else np.nan
                for k in BUDGETS
            ]
            ax.plot(
                range(len(BUDGETS)),
                yy,
                color=COLORS[n],
                marker=MARKERS[n],
                ms=8,
                lw=2.3,
                markeredgecolor="white",
                markeredgewidth=1.2,
            )
        # Draw nested markers when the two policies have the same score.
        for x, k in enumerate(BUDGETS):
            if all((n, k) in lookup for n in exp.GOLD):
                score = lookup[32, k][metric]
                if score != "" and score == lookup[64, k][metric]:
                    ax.plot(
                        x,
                        100 * score / 150,
                        marker=MARKERS[32],
                        markersize=5.8,
                        markeredgecolor="white",
                        color=COLORS[32],
                        zorder=4,
                    )
        ax.set_xticks(range(len(BUDGETS)), [f"{k:,}" for k in BUDGETS])
        ax.set_xlim(-0.14, len(BUDGETS) - 0.86)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.tick_params(colors=TEXT, labelsize=10, pad=6, length=0)
        for edge in ("bottom", "left"):
            ax.spines[edge].set_color("#d1dfea")
    fig.text(
        0.5,
        0.103,
        "Additional questions with verdict labels",
        ha="center",
        weight="bold",
        size=11,
        color=INK,
    )
    fig.text(
        0.5,
        0.038,
        "Each point starts from the SFT checkpoint for that line. One GRPO pass, four rollouts per question, seed 73. Budgets are equally spaced for display.",
        ha="center",
        size=9.25,
        color=TEXT,
    )
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / ("curves." + ext), dpi=200)
    plt.close(fig)


def reader(groups, summary):
    base = solo.sources(DS)
    questions = []
    reviewed = {x["id"]: x for x in exp.bank.lines(exp.bank.ROOT / "dev/fol.jsonl")}
    scope = summarize(groups, base, reviewed)
    flags = {x["id"]: x for x in exp.bank.lines(exp.bank.ROOT / "dev/audit.jsonl")}
    for i, (uid, x) in enumerate(base.items()):
        outputs = {}
        for (n, k), g in groups.items():
            r = g[i]
            assert r["id"] == uid
            outputs[f"{n}-{k}"] = {
                key: r[key]
                for key in (
                    "text",
                    "correct",
                    "prediction",
                    "reading",
                    "reading_note",
                    "equivalent",
                    "z3_reason",
                )
            }
            outputs[f"{n}-{k}"]["instances"] = scope.get((n, k, uid), {}).get(
                "instances", 0
            )
        questions.append(
            {
                "id": uid,
                "context": x["context"],
                "statement": x["statement"],
                "verdict": x["verdict"],
                "reference": checks.fol(x),
                "revised": checks.fol(reviewed[uid]),
                "audit": flags[uid]["prediction"],
                "outputs": outputs,
            }
        )
    data = json.dumps(
        {"questions": questions, "summary": summary}, ensure_ascii=False
    ).replace("<", "\\u003c")
    tpl = Path(__file__).with_suffix(".html").read_text()
    assert tpl.count("__DATA__") == 1
    (ROOT / "review.html").write_text(tpl.replace("__DATA__", data))


def progress(rows):
    states = {(x["train_n"], x["verdicts"]): x for x in rows}
    lines = [
        "# ProverQA verdict-only GRPO",
        "",
        "Each count uses 150 development questions. Faithfulness requires all premises and the query. A blank score means review is still in progress.",
        "",
        "| SFT gold | Fresh verdicts | Batches | Mixed groups | Correct | Faithful |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for key in [REFERENCE, *[(n, k) for k in BUDGETS for n in exp.GOLD]]:
        n, k = key
        if row := states.get(key):
            lines.append(
                f"| {n} | {k} | {row['batches']} | {row['mixed']} | {row['correct']} | {row['faithful']} |"
            )
        else:
            lines.append(f"| {n} | {k} | | | | |")
    lines.extend(
        [
            "",
            "The horizontal lines in the figure mark the 128-gold SFT model. The x-axis shows the sampled budgets in order.",
            "",
            "![Comparison](curves.png)",
            "",
        ]
    )
    (ROOT / "PROGRESS.md").write_text("\n".join(lines))


def build(final=False):
    groups, rows = report(final=final)
    export_csv(ROOT / "crossings.csv", list(compare(rows)))
    progress(rows)
    plot(rows)
    done = {(x["train_n"], x["verdicts"]): x for x in rows if not x["unread"]}
    complete = {key: groups[key] for key in done}
    export_csv(ROOT / "pairs.csv", list(contrasts(complete)))
    export_csv(ROOT / "slices.csv", list(slices(complete)))
    export_csv(ROOT / "outcomes.csv", list(outcomes(complete)))
    reader(complete, list(done.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--final", action="store_true")
    build(p.parse_args().final)
