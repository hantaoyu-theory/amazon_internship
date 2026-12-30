"""Display greedy development counts and paired differences by SFT allocation."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from . import verdict_alloc as study
from . import verify_clean as verify

ROOT = study.ROOT
INK = "#132d44"
SUB = "#46647a"
GRID = "#d9e5ec"
GOLD = "#08776f"
VERDICT = "#b2441b"
CONTROL = "#235fa2"
GRAY = "#77899a"
TITLES = {
    "correct": "Correct verdict",
    "faithful": "Faithful to English",
    "equivalent": "Z3 equivalence",
}
STYLES = [
    ("sft", "SFT at the switch", GRAY, "s"),
    ("fol", "GRPO with gold FOL", GOLD, "o"),
    ("verdict", "GRPO with verdict", VERDICT, "^"),
]


def render():
    src = study.sw.read(ROOT / "summary.json")
    assert src["final"]
    rows = src["allocations"][:-1]
    full = src["allocations"][-1]
    assert len(rows) == 6 and full["status"] == "SFT only"
    assert all(v["status"] == "measured" and v["dev_questions"] == 96 for v in rows)
    paired = {
        (int(x["epoch"]), x["metric"]): x
        for x in verify.sheet(ROOT / "contrasts.csv")
        if x["reference"].startswith("gold")
    }
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "pdf.fonttype": 42,
            "text.color": INK,
            "xtick.color": SUB,
            "ytick.color": SUB,
            "axes.titlecolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
        }
    )
    fig, axs = plt.subplots(
        2, 3, figsize=(15.8, 9.8), gridspec_kw={"height_ratios": [1.1, 0.87]}
    )
    fig.subplots_adjust(
        left=0.072, right=0.97, top=0.78, bottom=0.122, hspace=0.76, wspace=0.235
    )
    fig.text(
        0.038,
        0.932,
        "How much does the GRPO reward matter after SFT?",
        size=23,
        weight="bold",
    )
    fig.text(
        0.039,
        0.89,
        "Qwen3-1.7B   /   192 training questions   /   96 development questions   /   GRPO learning rate 1e-4   /   Seed 73",
        color=SUB,
        size=12,
    )
    handles = [
        Line2D(
            [0],
            [0],
            color=color,
            marker=marker,
            mec=color,
            mfc="white" if key == "sft" else color,
            lw=2,
            ls="--" if key == "sft" else "-",
            label=label,
        )
        for key, label, color, marker in STYLES
    ]
    handles.append(
        Line2D(
            [0],
            [0],
            color=CONTROL,
            marker="D",
            lw=0,
            label="Continued SFT at full budget",
        )
    )
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.03, 0.844),
        ncol=4,
        frameon=False,
        columnspacing=2,
        fontsize=11.5,
    )
    xs = np.arange(1, 7)
    for i, (key, title) in enumerate(TITLES.items()):
        a, b = axs[:, i]
        a.set_title(
            title + "   ·   out of 96", fontsize=13, pad=12, weight="bold", loc="left"
        )
        a.set_xlim(0.6, 7.46)
        a.set_axisbelow(True)
        a.axvspan(0.62, 1.38, color="#f0f5f8", zorder=-5)
        a.grid(axis="y", color=GRID, lw=0.8)
        a.tick_params(length=0, pad=6)
        a.set_xticks([*xs, 7], [*[str(x) for x in xs], "SFT\nonly"])
        a.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        vals = {k: [r[k + "_" + key] for r in rows] for k, _, _, _ in STYLES}
        peak = max([max(v) for v in vals.values()] + [full["sft_" + key]])
        bottom = min([min(v) for v in vals.values()] + [full["sft_" + key]])
        margin = (peak - bottom) * 0.13 + 1.1
        a.set_ylim(bottom - margin, peak + margin)
        for k, _, color, marker in STYLES:
            a.plot(
                xs,
                vals[k],
                ls="--" if k == "sft" else "-",
                lw=1.6 if k == "sft" else 2.4,
                marker=marker,
                ms={"sft": 10, "fol": 8.7, "verdict": 7.2}[k],
                mfc="white" if k == "sft" else color,
                mec=color if k == "sft" else "white",
                color=color,
            )
        a.plot(7, full["sft_" + key], marker="D", color=CONTROL, mec="white", ms=9)
        b.axvline(0, color="#879fb1", lw=1.5)
        b.set_xlim(-21, 13)
        b.set_xticks([-20, -15, -10, -5, 0, 5])
        b.set_ylim(6.65, 0.35)
        b.set_yticks(
            xs,
            labels=[f"{e} epoch" + ("s" if e > 1 else "") for e in xs]
            if i == 0
            else [],
        )
        b.set_axisbelow(True)
        b.grid(axis="x", color=GRID, lw=0.8)
        b.tick_params(length=0, pad=6)
        b.axhspan(0.5, 1.5, color="#f0f5f8", zorder=-5)
        for x in xs:
            diff = paired[x, key]
            v, lo, hi = [float(diff[k]) for k in ("delta_pp", "low_pp", "high_pp")]
            assert np.isclose(
                v, 100 * (vals["verdict"][x - 1] - vals["fol"][x - 1]) / 96
            )
            col = GOLD if v < 0 else VERDICT if v > 0 else GRAY
            b.hlines(x, lo, hi, colors=col, lw=2.1)
            b.vlines([lo, hi], x - 0.12, x + 0.12, colors=col, lw=1.4)
            b.plot(v, x, "o", ms=8, mec="white", color=col)
            assert -21 < lo <= v <= hi < 8
            b.text(
                12.4,
                x,
                f"{v:+.1f}" if v else "0.0",
                ha="right",
                va="center",
                color=col,
                fontsize=10,
                weight="bold",
            )
    fig.text(
        0.52, 0.458, "SFT epochs before GRPO", ha="center", weight="bold", fontsize=12
    )
    fig.text(
        0.039, 0.398, "Verdict reward minus gold-FOL reward", fontsize=16, weight="bold"
    )
    fig.text(
        0.39,
        0.398,
        "Percentage points with paired 95% intervals. Negative values favor gold FOL.",
        fontsize=11.5,
        color=SUB,
    )
    fig.text(
        0.039,
        0.052,
        "Each GRPO endpoint and the SFT-only control used about 4.8 × 10¹⁵ model FLOPs. The gray line shows the lower-cost starting checkpoints.",
        fontsize=11,
        color=SUB,
    )
    fig.text(
        0.039,
        0.018,
        "The shaded row and column highlight one SFT epoch (14.7% of the target). Faithfulness comes from AI review against the English.",
        fontsize=11,
        color=SUB,
    )
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / ("rewards." + ext), dpi=151, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    render()
