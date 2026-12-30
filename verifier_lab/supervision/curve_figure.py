"""Gold FOL loss by dataset and its unweighted mean at measured step fractions."""

import csv
from math import isclose
from statistics import mean

from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter

from .curve_data import DEST, LABEL
from .curve_train import ARMS

STYLE = {
    "sft": ("#185ca8", "o"),
    "sft_grpo": ("#007765", "s"),
    "sft_opd": ("#bc4b07", "^"),
}
TITLES = {
    "proverqa": "ProverQA",
    "proofwriter": "ProofWriter",
    "prontoqa": "ProntoQA",
    "all": "Three-dataset average",
}
INK = "#14283e"
SUB = "#50657b"


def measurements(rows):
    curves = {}
    for r in rows:
        if r["arm"] not in ARMS[1:] or r["source"] not in ("start", "repeat"):
            continue
        key = (int(r["problems"]), r["arm"])
        point = curves.setdefault(key, {}).setdefault(float(r["step_pct"]), {})
        ds = r["dataset"]
        assert ds not in point and int(r["count"]) == (96 if ds == "all" else 32)
        point[ds] = float(r["dev_loss"])
    for points in curves.values():
        assert min(points) == 0 and max(points) == 100
        for p in points.values():
            assert p.keys() == TITLES.keys()
            assert isclose(
                p["all"], mean(v for ds, v in p.items() if ds != "all"), abs_tol=1e-14
            )
    return curves


def panel(ax, curves, n, ds):
    if ds == "all":
        ax.set_facecolor("#eff7f7")
    for arm in ARMS[1:]:
        color, marker = STYLE[arm]
        values = curves[n, arm]
        x = sorted(values)
        ax.plot(
            x,
            [values[step][ds] for step in x],
            color=color,
            lw=2.2,
            marker=marker,
            ms=6.3,
            markeredgecolor="white",
            markeredgewidth=0.65,
            label=LABEL[arm],
        )
    ax.set_xlim(-3, 103)
    ax.set_xticks(range(0, 101, 20))
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    digits = 3 if ds in ("proverqa", "all") else 5 if n == 192 else 4
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:." + str(digits) + "f}"))
    ax.margins(y=0.11)
    ax.grid(color="#dce5ed", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6, labelsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)


def figure(curves, sizes):
    overview = len(sizes) > 1
    fig, axes = plt.subplots(
        2, 4 if overview else 2, figsize=(17.2, 7.8) if overview else (11.6, 7.2)
    )
    fig.subplots_adjust(
        left=0.106 if overview else 0.096,
        right=0.979,
        top=0.755,
        bottom=0.153,
        hspace=0.41 if overview else 0.55,
        wspace=0.37 if overview else 0.26,
    )
    title = (
        "Development loss during post-training"
        if overview
        else f"Development loss  ·  {sizes[0]} training questions"
    )
    fig.text(0.028, 0.928, title, fontsize=21 if overview else 18, weight="bold")
    fig.text(
        0.029,
        0.871,
        "Gold FOL negative log-likelihood in nats per token. Lower is better. Each dataset has equal weight in the average.",
        fontsize=11,
        color=SUB,
    )
    for i, n in enumerate(sizes):
        if overview:
            fig.text(
                0.038, 0.635 - 0.356 * i, str(n), ha="center", size=16, weight="bold"
            )
            fig.text(
                0.038, 0.607 - 0.356 * i, "questions", ha="center", size=9, color=SUB
            )
        for j, ds in enumerate(TITLES):
            ax = axes[i, j] if overview else axes.flat[j]
            panel(ax, curves, n, ds)
            if not i:
                ax.set_title(TITLES[ds], size=13, weight="bold", pad=11, color=INK)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.987, 0.975),
        frameon=False,
        ncol=3,
        fontsize=11 if overview else 10,
        columnspacing=1.25,
        handletextpad=0.5,
    )
    fig.text(
        0.52,
        0.073,
        "Percentage of each method’s continuation batch steps",
        ha="center",
        weight="bold",
        fontsize=11,
    )
    fig.text(
        0.52,
        0.022,
        "0% is the shared three-epoch SFT model. Each dataset has 32 development questions. Markers show measured checkpoints.",
        ha="center",
        fontsize=10,
        color=SUB,
    )
    return fig


def plot():
    with (DEST / "development.csv").open() as f:
        curves = measurements(csv.DictReader(f))
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": INK,
            "axes.labelcolor": SUB,
            "xtick.color": SUB,
            "ytick.color": SUB,
            "font.size": 10,
            "pdf.fonttype": 42,
        }
    )
    for sizes in ((192, 768), (192,), (768,)):
        fig = figure(curves, sizes)
        name = "development_loss" if len(sizes) > 1 else f"development_loss_{sizes[0]}"
        fig.savefig(DEST / (name + ".png"), dpi=160)
        if len(sizes) > 1:
            fig.savefig(DEST / (name + ".pdf"))
        plt.close(fig)


if __name__ == "__main__":
    plot()
