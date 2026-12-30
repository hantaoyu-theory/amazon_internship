"""Static charts for development accuracy. Only measured checkpoints get markers."""

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects

from supervision import substitution as ex
from supervision.substitution_fixed_sft import GRID, ROOT
from supervision.substitution_matched import CONFIRM

INK, DIM, GRIDLINE = "#112d46", "#506780", "#d8e3ea"
COLORS = ("#1765a7", "#087568", "#944912", "#6e48a2", "#305568")
BG = "#f4f8fa"
FONT = {
    "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
    "text.color": INK,
    "axes.titlecolor": INK,
}


def output(fig, stem):
    for fmt in ["png", "pdf"]:
        fig.savefig(ROOT / f"{stem}.{fmt}", dpi=170, facecolor="white")
    plt.close(fig)


def axes(ax, lo, ticks, ylabels, xlabels):
    ax.set_facecolor(BG)
    ax.set_axisbelow(True)
    ax.set_xlim(-0.115, 1.115)
    ax.set_ylim(lo, 102)
    ax.set_yticks(ticks, [f"{t}%" if ylabels else "" for t in ticks])
    ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"] if xlabels else [""] * 3)
    ax.tick_params(length=0, labelsize=9.5, pad=5, colors=DIM)
    ax.grid(axis="y", color=GRIDLINE, linewidth=0.8)
    ax.spines[:].set_visible(False)


def series(ax, rows, color, reference=None, metric="accuracy"):
    if reference is not None:
        ax.axhline(reference, color="#70879a", ls=(0, (4, 3)), lw=1.2)
    if not rows:
        ax.text(0.5, 0.44, "Pending", ha="center", transform=ax.transAxes, color=DIM)
        return
    xx, yy = zip(*[(r["fraction"], r[f"{metric}_pct"]) for r in rows], strict=True)
    pending = "half" not in {r["checkpoint"] for r in rows}
    ax.plot(
        xx,
        yy,
        color=color,
        marker="o",
        markersize=7.5,
        lw=2.3,
        markeredgewidth=1.2,
        markeredgecolor="white",
        linestyle="none" if pending else "-",
    )
    if pending:
        ax.text(
            0.50,
            0.33,
            "Midpoint pending",
            ha="center",
            transform=ax.transAxes,
            color=DIM,
            fontsize=9,
        )
    for x, y in zip(xx, yy, strict=True):
        label = ax.annotate(
            f"{y:.1f}",
            (x, y),
            xytext=(0, 7 if y < 90 else -17),
            textcoords="offset points",
            ha="center",
            fontsize=10.4,
            color=INK,
            weight="bold",
        )
        label.set_path_effects([patheffects.withStroke(linewidth=2.5, foreground=BG)])


def grid(curves):
    if not all((73, m, x) in curves for m in ex.GOLD[:-1] for x in GRID):
        return
    reference = curves[73, 512, 0][-1]["accuracy_pct"]
    fig, axs = plt.subplots(4, 4, figsize=(14.1, 9.9))
    fig.subplots_adjust(
        left=0.126, right=0.984, bottom=0.139, top=0.816, hspace=0.13, wspace=0.065
    )
    fig.text(0.028, 0.936, "Verdict accuracy during GRPO", size=22, weight="bold")
    fig.text(
        0.028,
        0.892,
        f"ProverQA   /   150 development questions   /   Seed 73     •     Dashed line shows 512-gold SFT at {reference:.1f}%.",
        size=12,
        color=DIM,
    )
    for j, x in enumerate(GRID):
        axs[0, j].set_title(
            f"{x:,} verdicts", color=COLORS[j], size=13, weight="bold", pad=11
        )
        for i, m in enumerate(ex.GOLD[:-1]):
            ax = axs[i, j]
            axes(ax, 24, [40, 60, 80], j == 0, i == 3)
            if j == 0:
                y = (ax.get_position().y0 + ax.get_position().y1) / 2
                fig.text(0.045, y + 0.003, str(m), size=17, ha="center", weight="bold")
                fig.text(
                    0.045, y - 0.021, "gold FOL", size=10.5, color=DIM, ha="center"
                )
            series(ax, curves[73, m, x], COLORS[j], reference)
    fig.text(
        0.555,
        0.068,
        "Share of GRPO compute used",
        ha="center",
        size=12.5,
        weight="bold",
    )
    fig.text(
        0.555,
        0.027,
        "0% is the SFT checkpoint for that row. Each marker is a greedy evaluation. Lines connect the measured checkpoints.",
        ha="center",
        size=10.8,
        color=DIM,
    )
    output(fig, "accuracy_curves")


def sft(curves):
    if not all((73, m, 0) in curves for m in ex.GOLD):
        return
    fig, axs = plt.subplots(1, 5, figsize=(14.1, 4.55))
    fig.subplots_adjust(left=0.06, right=0.982, top=0.665, bottom=0.237, wspace=0.065)
    fig.text(
        0.028,
        0.866,
        "Verdict accuracy during supervised fine-tuning",
        size=21,
        weight="bold",
    )
    fig.text(
        0.028,
        0.768,
        "ProverQA   /   150 development questions   /   Seed 73     •     Each run has the same SFT compute budget.",
        size=11.8,
        color=DIM,
    )
    for j, m in enumerate(ex.GOLD):
        ax = axs[j]
        axes(ax, -6, [0, 20, 40, 60, 80], j == 0, True)
        ax.set_title(f"{m} gold FOL", size=12, weight="bold", pad=9, color=COLORS[j])
        series(ax, curves[73, m, 0], COLORS[j])
    fig.text(
        0.52, 0.105, "Share of SFT compute used", ha="center", size=12.5, weight="bold"
    )
    fig.text(
        0.52,
        0.031,
        "0% is the frozen Qwen3-1.7B model. The midpoint uses the saved adapter near half of the actual SFT compute.",
        ha="center",
        size=10.5,
        color=DIM,
    )
    output(fig, "accuracy_sft")


def repeats(curves):
    if not any(seed != 73 and x for seed, m, x in curves):
        return
    fig, axs = plt.subplots(3, len(CONFIRM), figsize=(15.2, 8.6))
    fig.subplots_adjust(
        left=0.101, right=0.984, top=0.789, bottom=0.153, wspace=0.06, hspace=0.12
    )
    fig.text(
        0.025, 0.925, "Verdict accuracy across training seeds", size=21, weight="bold"
    )
    fig.text(
        0.025,
        0.873,
        "ProverQA   /   150 development questions   /   Each column uses the same label counts. The seed changes the training sample and optimization.",
        size=11.4,
        color=DIM,
    )
    for j, (m, x) in enumerate(CONFIRM):
        axs[0, j].set_title(
            f"{m} gold + {x:,} verdicts", size=11.8, weight="bold", pad=10
        )
        for i, seed in enumerate(ex.SEEDS):
            ax = axs[i, j]
            axes(ax, -5, [0, 20, 40, 60, 80], j == 0, i == 2)
            if j == 0:
                y = (ax.get_position().y0 + ax.get_position().y1) / 2
                fig.text(0.033, y + 0.01, "Seed", size=10, ha="center", color=DIM)
                fig.text(
                    0.033, y - 0.019, str(seed), size=15, weight="bold", ha="center"
                )
            series(ax, curves.get((seed, m, x)), COLORS[i])
    fig.text(
        0.541,
        0.076,
        "Share of GRPO compute used",
        ha="center",
        size=12.5,
        weight="bold",
    )
    fig.text(
        0.541,
        0.029,
        "Each row starts at its own SFT model. The last seed includes extra checkpoints near 25% and 75%.",
        ha="center",
        color=DIM,
        size=10.5,
    )
    output(fig, "accuracy_repeats")


def refinements(curves):
    keys = sorted(k for k in curves if k[0] == 73 and k[2] and k[2] not in GRID)
    if not keys:
        return
    fig, axs = plt.subplots(2, 3, figsize=(13.5, 7.6))
    fig.subplots_adjust(
        left=0.069, right=0.979, top=0.774, bottom=0.15, hspace=0.37, wspace=0.089
    )
    fig.text(
        0.03,
        0.913,
        "Verdict accuracy at additional label budgets",
        size=21,
        weight="bold",
    )
    fig.text(
        0.03,
        0.85,
        "ProverQA   /   150 development questions   /   Seed 73     •     These six label budgets were selected after reviewing the original grid.",
        size=11,
        color=DIM,
    )
    for j, ax in enumerate(axs.flat):
        if j >= len(keys):
            ax.set_visible(False)
            continue
        _, m, x = keys[j]
        axes(ax, -5, [0, 20, 40, 60, 80], j % 3 == 0, True)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_title(f"{m} gold + {x:,} verdicts", size=12, weight="bold", pad=9)
        series(ax, curves[keys[j]], COLORS[ex.GOLD.index(m)])
    fig.text(
        0.523,
        0.055,
        "Share of GRPO compute used",
        ha="center",
        size=12.5,
        weight="bold",
    )
    output(fig, "accuracy_followup")


def quarters(curves, metric="accuracy"):
    seed = 293
    title = {"accuracy": "Verdict accuracy", "faithfulness": "Strict faithfulness"}[
        metric
    ]
    keys = [(seed, m, 0) for m in ex.GOLD[:-1]] + [(seed, m, x) for m, x in CONFIRM]
    complete = [k for k in keys if len(curves.get(k, [])) == 5]
    if len(complete) < 4:
        return
    stages = [("SFT", complete[:4])]
    if len(complete) > 4:
        stages.append(("GRPO", complete[4:]))
    h = 1.95 + len(stages) * 2.58
    fig = plt.figure(figsize=(15.15, h))
    fig.text(
        0.03,
        1 - 0.55 / h,
        f"{title} at quarter intervals",
        size=20,
        weight="bold",
    )
    fig.text(
        0.03,
        1 - 0.96 / h,
        "ProverQA    /    150 development questions    /    Seed 293      •      This seed uses 32 to 256 gold translations. The 512-gold baseline was trained on seed 73.",
        color=DIM,
        size=11.35,
    )
    for i, (stage, group) in enumerate(stages):
        bot = (0.69 + (len(stages) - i - 1) * 2.58) / h
        fig.text(0.038, bot + 0.88 / h, stage, weight="bold", ha="center", size=12)
        step = 0.884 / max(3, len(group))
        for j, k in enumerate(group):
            _, m, x = k
            ax = fig.add_axes((0.093 + j * step, bot, step - 0.013, 1.76 / h))
            axes(ax, -5, [0, 20, 40, 60, 80], j == 0, True)
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
            ax.set_title(
                f"{m} gold" + (f" + {x:,} verdicts" if x else " translations"),
                size=11.8,
                weight="bold",
                pad=8,
            )
            series(ax, curves[k], COLORS[ex.GOLD.index(m)], metric=metric)
    fig.text(
        0.53,
        0.115 / h,
        "Share of the current stage’s estimated compute. Each marker is a greedy evaluation on the same 150 questions.",
        size=10.6,
        color=DIM,
        ha="center",
    )
    stem = f"{metric}_seed293"
    output(fig, stem)
    for path in (Path("."), Path("paper/curves")):
        shutil.copyfile(ROOT / f"{stem}.png", path / f"{stem}.png")


def render(curves):
    with plt.rc_context(FONT):
        grid(curves)
        sft(curves)
        repeats(curves)
        refinements(curves)
        quarters(curves)
