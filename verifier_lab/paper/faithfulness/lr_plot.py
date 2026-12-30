"""Draw the greedy development scores and paired changes from one SFT epoch."""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from . import lr_study as study

ROOT = study.ROOT
INK, SUB, GRID = "#152F45", "#4A6479", "#D9E4EC"
MAIN, TRAIN, DEV = "#215DA8", "#A34E11", "#007766"
LABELS = {
    "sft1": "1 SFT epoch",
    "sft2": "2 SFT epochs",
    "sft_only": "Continued SFT",
    **{t: "GRPO   " + t for t in study.lr.RATES},
}


def axes_style(ax):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.85)
    ax.tick_params(length=0, pad=7)
    ax.tick_params(axis="x", labelsize=10.5, colors=SUB)


def scores(axes, rows):
    """Keep the unit, reference and horizontal scale identical across measures."""
    tags = ["sft1", *[k for k in study.lr.RATES if k in rows], "sft_only", "sft2"]
    ypos = np.arange(len(tags), dtype=float)
    ypos[1:] += 0.38
    ypos[-2:] += 0.38
    left = max(
        0,
        min(
            int(r[k])
            for r in rows.values()
            for k in ("correct", "faithful", "equivalent")
        )
        // 10
        * 10
        - 10,
    )
    for i, (ax, (key, title)) in enumerate(
        zip(
            axes,
            [
                ("correct", "Correct verdict"),
                ("faithful", "Faithful to English"),
                ("equivalent", "Z3 equivalence"),
            ],
            strict=True,
        )
    ):
        axes_style(ax)
        ax.set_title(title, fontsize=13, loc="left", pad=11, weight="bold")
        ax.set_ylim(ypos[-1] + 0.52, -0.55)
        ax.set_xlim(left, 101)
        ax.set_xticks(np.arange(left, 91, 10))
        ax.set_yticks(ypos, labels=[LABELS[k] for k in tags] if i == 0 else [])
        ax.tick_params(axis="y", labelsize=11.4)
        ax.axhspan(ypos[1] - 0.6, ypos[-3] + 0.6, color="#F0F5FA", zorder=-2)
        ax.axvline(int(rows["sft1"][key]), color="#859CAE", lw=1.2, ls="--")
        for y, k in zip(ypos, tags, strict=True):
            val = int(rows[k][key])
            grpo = k in study.lr.RATES
            col = MAIN if grpo else SUB
            ax.hlines(y, left, val, colors=col, lw=2, alpha=0.46)
            ax.plot(val, y, "o" if grpo else "D", color=col, ms=8, mec="white", mew=1.1)
            ax.annotate(
                str(val),
                (val, y),
                xytext=(8, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                weight="bold",
                color=col,
                fontsize=11,
            )


def changes(axes, data):
    tags = [t for t in study.lr.RATES if t in data]
    high = max(float(v["high_pp"]) for table in data.values() for v in table.values())
    low = min(float(v["low_pp"]) for table in data.values() for v in table.values())
    right, left = max(1.0, high), min(-1.0, low)
    span = right - left
    for i, (ax, (metric, title)) in enumerate(
        zip(
            axes,
            [("pass", "Z3 pass rate"), ("correct", "Verdict accuracy")],
            strict=True,
        )
    ):
        axes_style(ax)
        ax.set_title(
            title + "   ·   percentage points",
            fontsize=13,
            loc="left",
            pad=11,
            weight="bold",
        )
        ax.set_ylim(len(tags) - 0.51, -0.51)
        ax.set_xlim(left - 0.04 * span, right + 0.18 * span)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
        ax.axvline(0, color="#8095A2", lw=1.5)
        ax.set_yticks(range(len(tags)), labels=tags if not i else [])
        ax.tick_params(axis="y", labelsize=11.5)
        for j, tag in enumerate(tags):
            for split, col, offset, mark in [
                ("train", TRAIN, -0.178, "o"),
                ("dev", DEV, 0.178, "s"),
            ]:
                row = data[tag][metric, split]
                lo, d, hi = [float(row[k]) for k in ("low_pp", "delta_pp", "high_pp")]
                y = j + offset
                ax.hlines(y, lo, hi, lw=2, color=col)
                ax.vlines([lo, hi], y - 0.064, y + 0.064, lw=1.6, color=col)
                ax.plot(d, y, mark, ms=7.8, mec="white", mew=1.1, color=col)
                ax.annotate(
                    f"{d:+.1f}",
                    (hi, y),
                    xytext=(6, 0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=10.2,
                    weight="bold",
                    color=col,
                )


def render(partial=False):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": INK,
            "axes.titlecolor": INK,
            "ytick.color": INK,
            "font.size": 11,
            "pdf.fonttype": 42,
        }
    )
    rows = {r["policy"]: r for r in study.verify.sheet(ROOT / "summary.csv")}
    data = {}
    for k in study.lr.RATES:
        src = ROOT / f"sampled_{k}.json"
        if src.exists():
            data[k] = {
                (v["metric"], v["split"]): v
                for v in study.sw.read(src)["summary"]
                if v["subset"] == "all"
            }
    if not partial:
        assert set(rows) == set(LABELS) and set(data) == set(study.lr.RATES)
        assert all(int(r["n"]) == 96 for r in rows.values())
        assert all(
            r["pairs"] == (1536 if s == "train" else 768)
            for tab in data.values()
            for (_, s), r in tab.items()
        )
    fig = plt.figure(figsize=(13.5, 10.6), facecolor="white")
    top = fig.add_gridspec(
        ncols=3, nrows=1, left=0.153, right=0.966, top=0.827, bottom=0.512, wspace=0.173
    )
    bottom = fig.add_gridspec(
        ncols=2, nrows=1, left=0.108, right=0.966, top=0.325, bottom=0.106, wspace=0.13
    )
    fig.text(
        0.038,
        0.943,
        "GRPO learning rates after one epoch of SFT",
        fontsize=23,
        weight="bold",
    )
    fig.text(
        0.038,
        0.911,
        "Qwen3-1.7B    /    192 training questions    /    Gold formulas    /    Seed 73"
        + ("    /    In progress" if partial else ""),
        fontsize=12,
        color=SUB,
    )
    fig.text(0.038, 0.867, "Greedy decoding", fontsize=15, weight="bold")
    fig.text(
        0.22,
        0.867,
        "Development counts out of 96. Dashed lines mark the one-epoch starting score.",
        fontsize=11,
        color=SUB,
    )
    scores(top.subplots(), rows)
    fig.text(
        0.038,
        0.45,
        "GRPO and continued SFT used about 4.8 × 10¹⁵ model FLOPs. The one- and two-epoch SFT checkpoints used 15% and 29% of that target.",
        fontsize=10.6,
        color=SUB,
    )
    fig.text(
        0.038, 0.392, "Sampling gains over one SFT epoch", fontsize=15, weight="bold"
    )
    fig.legend(
        handles=[
            Line2D([], [], color=c, marker=m, ms=7, lw=2, label=l)
            for c, m, l in [(TRAIN, "o", "Training"), (DEV, "s", "Development")]
        ],
        loc="lower right",
        bbox_to_anchor=(0.967, 0.379),
        ncol=2,
        frameon=False,
        fontsize=11,
    )
    changes(bottom.subplots(), data)
    fig.text(
        0.038,
        0.032,
        "Eight draws per question at temperature 0.8. Bars show 95% paired bootstrap intervals over questions, stratified by dataset.",
        fontsize=11,
        color=SUB,
    )
    for ext in ("png", "pdf"):
        path = ROOT / (("preview" if partial else "learning_rates") + "." + ext)
        fig.savefig(path, dpi=154)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    render(parser.parse_args().partial)
