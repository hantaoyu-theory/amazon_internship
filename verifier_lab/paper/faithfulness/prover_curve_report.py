"""Plots, paired changes and an offline reader for the completed ProverQA curves."""

import itertools
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

from .prover_curve import DS, ROOT, STEPS, checks, export_csv, report, solo
from .solo_report import paired

COLORS = {32: "#1166aa", 64: "#008470", 128: "#bb4808"}
MARKERS = {32: "o", 64: "s", 128: "^"}
INK, TEXT = "#162c43", "#496079"


def contrasts(groups):
    rng = np.random.default_rng(73)
    for n, steps in STEPS.items():
        for a, b in itertools.combinations(steps, 2):
            before, after = groups[n, a], groups[n, b]
            assert [r["id"] for r in before] == [r["id"] for r in after]
            strata = [r["id"].split(":")[1] for r in before]
            for metric in ("correct", "faithful", "valid", "equivalent"):
                delta = [
                    y[metric] - x[metric] for x, y in zip(before, after, strict=True)
                ]
                yield {
                    "train_n": n,
                    "from": a,
                    "to": b,
                    "metric": metric,
                    "changed_texts": sum(
                        x["text"] != y["text"]
                        for x, y in zip(before, after, strict=True)
                    ),
                    **paired(delta, strata, rng),
                }


def plot(summary, *, compute=False):
    axis = "flops_pct" if compute else "steps_pct"
    boundary = 40 if compute else 100 * 66 / 93
    stem = "curves_flops" if compute else "curves"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.45))
    fig.subplots_adjust(left=0.059, right=0.98, top=0.736, bottom=0.244, wspace=0.244)
    fig.text(
        0.035,
        0.91,
        "ProverQA   /   Development performance during SFT",
        size=19.5,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.035,
        0.832,
        "Each line follows one run on the same 150 development questions. Shading marks the approximate start of continued SFT."
        if compute
        else "Each line follows one run on the same 150 development questions. Shading marks the continued SFT stage.",
        size=11.5,
        color=TEXT,
    )
    handles = [
        Line2D(
            [],
            [],
            color=COLORS[n],
            marker=MARKERS[n],
            ms=7,
            lw=2.2,
            markeredgecolor="white",
            label=f"{n} examples",
        )
        for n in STEPS
    ]
    fig.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.984, 0.961),
        ncol=3,
        frameon=False,
        columnspacing=1.5,
        handletextpad=0.45,
        fontsize=11,
        labelcolor=INK,
    )
    for ax, (metric, title) in zip(
        axes,
        [
            ("accuracy", "Verdict accuracy"),
            ("faithfulness", "Strict faithfulness"),
            ("nll", "Gold FOL loss  ·  nats per token"),
        ],
        strict=True,
    ):
        ax.set_title(title, pad=11, color=INK, weight="bold", fontsize=13, loc="left")
        ax.set_xlim(9 if compute else 20, 102.5)
        ax.set_xticks(
            [13, 26, 40, 53, 66, 79, 100] if compute else [24, 47, 71, 84, 100]
        )
        ax.xaxis.set_major_formatter(PercentFormatter(100, 0))
        ax.axvspan(boundary, 102.5, color="#ecf4f6", lw=0, zorder=-3)
        ax.axvline(boundary, color="#8095a6", linestyle=(0, (3, 3)), lw=1)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d7e2ea", linewidth=0.85)
        for n, steps in STEPS.items():
            rows = [x for x in summary if x["train_n"] == n]
            assert [x["step"] for x in rows] == list(steps)
            ax.plot(
                [x[axis] for x in rows],
                [x[metric] for x in rows],
                color=COLORS[n],
                lw=2.25,
                marker=MARKERS[n],
                mec="white",
                mew=0.85,
                ms=6.9 if n != 128 else 7.5,
            )
        ax.margins(y=0.095)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
        if metric != "nll":
            ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.tick_params(axis="both", length=0, pad=7, labelsize=10.5, colors=TEXT)
        for spine in ax.spines.values():
            spine.set_color("#cbd8e3")
    fig.text(
        0.52,
        0.115,
        "Share of each run’s estimated training FLOPs"
        if compute
        else "Share of each run’s optimizer steps",
        ha="center",
        weight="bold",
        color=INK,
        fontsize=12,
    )
    fig.text(
        0.52,
        0.043,
        "The stage boundary at 71% of steps corresponds to 39–40% of training FLOPs. Each marker is a saved checkpoint. One training seed.",
        ha="center",
        color=TEXT,
        fontsize=10.5,
    )
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / f"{stem}.{ext}", dpi=180, facecolor="white")
    plt.close(fig)


def reader(groups, summary):
    inputs = solo.sources(DS)
    questions = []
    for i, (uid, x) in enumerate(inputs.items()):
        outputs = {}
        for (n, step), rows in groups.items():
            r = rows[i]
            assert r["id"] == uid
            outputs[f"{n}-{step}"] = {
                k: r[k]
                for k in (
                    "text",
                    "correct",
                    "prediction",
                    "reading",
                    "reading_note",
                    "equivalent",
                    "z3_reason",
                )
            }
        questions.append(
            {
                "id": uid,
                "context": x["context"],
                "statement": x["statement"],
                "verdict": x["verdict"],
                "reference": checks.fol(x),
                "outputs": outputs,
            }
        )
    data = json.dumps(
        {"questions": questions, "summary": summary}, ensure_ascii=False
    ).replace("<", "\\u003c")
    template = Path(__file__).with_suffix(".html").read_text()
    assert template.count("__DATA__") == 1
    (ROOT / "review.html").write_text(template.replace("__DATA__", data))


if __name__ == "__main__":
    groups, summary = report(final=True)
    export_csv(ROOT / "pairs.csv", list(contrasts(groups)))
    plot(summary)
    plot(summary, compute=True)
    reader(groups, summary)
