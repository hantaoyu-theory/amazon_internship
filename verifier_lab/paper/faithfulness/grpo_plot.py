"""Plot matched changes in sampled reward and reference likelihood."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from supervision import clean_sweep as sweep

from .grpo_diagnosis import ROOT

INK = "#152f42"
MUTED = "#49667a"
GRID = "#dbe5e8"
TRAIN = "#186196"
DEV = "#007765"
MIXED = "#684f88"


def render():
    scores = sweep.read(ROOT / "scores.json")
    rates = {
        (r["split"], r["subset"]): r for r in scores["summary"] if r["metric"] == "pass"
    }
    nll = {
        (r["stage"], r["split"], r["subset"]): r["nll"]
        for r in sweep.read(ROOT / "gold_loss.json")
    }
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.spines.bottom": False,
        }
    )
    fig = plt.figure(figsize=(14.3, 8.1))
    fig.text(
        0.043,
        0.917,
        "Did GRPO improve the one-epoch SFT model?",
        weight="bold",
        fontsize=24,
        color=INK,
    )
    fig.text(
        0.044,
        0.864,
        "Qwen3-1.7B   /   Seed 73   /   16 GRPO updates   /   192 training questions   /   96 development questions",
        color=MUTED,
        fontsize=12,
    )
    fig.text(
        0.044,
        0.777,
        "Change in sampled Z3 pass rate",
        fontsize=15.5,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.044,
        0.734,
        "Percentage points, with paired 95% bootstrap intervals",
        color=MUTED,
        fontsize=11,
    )
    fig.text(0.61, 0.777, "Gold formula loss", fontsize=15.5, color=INK, weight="bold")
    fig.text(
        0.61,
        0.734,
        "Negative log-likelihood in nats per token. Lower is better.",
        color=MUTED,
        fontsize=11,
    )
    ax = fig.add_axes((0.204, 0.255, 0.227, 0.402))
    lines = [
        ("train", "all", "Training", TRAIN),
        ("train", "mixed", "Training · mixed", MIXED),
        ("train", "all_fail", "Training · all fail", TRAIN),
        ("train", "all_pass", "Training · all pass", TRAIN),
        ("dev", "all", "Development", DEV),
    ]
    rows = [rates[(split, sub)] for split, sub, _, _ in lines]
    low = min(-0.8, min(r["low_pp"] for r in rows))
    high = max(0.8, max(r["high_pp"] for r in rows))
    span = high - low
    ax.set_xlim(low - 0.1 * span, high + 0.1 * span)
    ax.set_ylim(4.55, -0.55)
    ax.axvline(0, c="#76909f", lw=1.4, zorder=2)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    ax.grid(axis="x", color=GRID, zorder=0)
    ax.set_axisbelow(True)
    ax.set_yticks([])
    ax.tick_params(colors=MUTED, length=0, pad=8, labelsize=10)
    for xpos, title in [(-0.70, "Question set"), (1.34, "Change")]:
        ax.text(
            xpos,
            -0.85,
            title,
            transform=ax.get_yaxis_transform(),
            ha="left" if xpos < 0 else "right",
            fontsize=10,
            weight="bold",
            color=MUTED,
        )
    for j, ((_, _, name, c), r) in enumerate(zip(lines, rows, strict=True)):
        mid = r["delta_pp"]
        ax.errorbar(
            mid,
            j,
            xerr=[[mid - r["low_pp"]], [r["high_pp"] - mid]],
            fmt="o",
            color=c,
            ms=8,
            mec="white",
            mew=1.2,
            elinewidth=2.6,
            capsize=5,
            zorder=3,
        )
        trans = ax.get_yaxis_transform()
        ax.text(
            -0.70,
            j - 0.12,
            name,
            va="center",
            color=INK,
            ha="left",
            transform=trans,
            weight="bold",
            fontsize=11,
        )
        ax.text(
            -0.70,
            j + 0.19,
            f"{r['before_percent']:.2f}% → {r['after_percent']:.2f}%",
            va="center",
            ha="left",
            transform=trans,
            color=MUTED,
            fontsize=10,
        )
        ax.text(
            1.34,
            j,
            f"{mid:+.2f}" if mid else "0.00",
            va="center",
            ha="right",
            transform=trans,
            color=c,
            weight="bold",
            fontsize=12,
        )
    ax.set_xlabel("Percentage points", color=MUTED, labelpad=8)
    bx = fig.add_axes((0.647, 0.255, 0.312, 0.402))
    xs = np.arange(0, 18, 2)
    raw = []
    for split, c, name in [("train", TRAIN, "Training"), ("dev", DEV, "Development")]:
        values = [nll["before", split, "all"]] + [
            nll[f"batch{i}", split, "all"] for i in range(1, 9)
        ]
        second = nll["sft2", split, "all"]
        raw.extend([*values, second])
        bx.plot(
            xs, values, color=c, marker="o", markeredgecolor="white", lw=2.4, label=name
        )
        bx.plot(20, second, color=c, marker="D", ms=8, markeredgecolor="white")
    bx.axvline(18, c=GRID, lw=1.3, ls="--")
    bx.set_xlim(-1, 22)
    bx.set_ylim(0, max(raw) * 1.21)
    bx.set_xticks([0, 4, 8, 12, 16, 20], ["0", "4", "8", "12", "16", "SFT × 2"])
    bx.set_xlabel("GRPO updates                ", color=MUTED, labelpad=8)
    bx.tick_params(colors=MUTED, length=0, pad=8, labelsize=10)
    bx.yaxis.set_major_locator(MaxNLocator(nbins=5))
    bx.set_axisbelow(True)
    bx.grid(axis="y", color=GRID)
    bx.legend(
        frameon=False,
        loc="upper left",
        ncol=2,
        borderaxespad=0.1,
        labelcolor=INK,
        fontsize=10,
    )
    fig.text(
        0.044,
        0.107,
        "We drew eight samples per question before and after GRPO at temperature 0.8. Group labels refer to the four original training rollouts.",
        color=MUTED,
        fontsize=10.7,
    )
    fig.text(
        0.044,
        0.065,
        "Intervals resample questions within datasets. Diamonds show a second SFT epoch as a separate reference with a smaller compute budget.",
        color=MUTED,
        fontsize=10.7,
    )
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / ("diagnosis." + ext), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    render()
