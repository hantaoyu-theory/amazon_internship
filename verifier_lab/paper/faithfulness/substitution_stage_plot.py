"""Plot SFT and GRPO on sequential, independently normalized compute axes."""

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from supervision.substitution_fixed_sft import GRID, ROOT

from .substitution_stages import N, sheet

INK, DIM, GUIDE = "#10293f", "#476078", "#dce6ec"
TARGET, START = "#26384c", "#246bc1"
COLORS = ["#b9431b", "#00816e", "#824ca1", "#9c6803"]
SYMBOLS = ["D", "s", "^", "v"]


def endpoints(fig, g, starts, baseline, target):
    """Use the fourth panel of a three-panel figure to compare endpoint gaps."""
    tab = fig.add_axes((0.55, 0.17, 0.427, 0.224))
    tab.set_xlim(0, 1)
    tab.set_ylim(0, 1)
    tab.axis("off")
    tab.set_title(
        f"Final gap to {baseline} gold SFT",
        weight="bold",
        fontsize=14,
        loc="left",
        pad=11,
        color=INK,
    )
    tab.text(
        0,
        0.92,
        "Percentage points above or below the reference",
        color=DIM,
        fontsize=11.5,
    )
    tab.text(0, 0.73, "Gold", color=DIM, weight="bold", fontsize=10.8)
    for col, (x, color) in enumerate(zip((0, *GRID), (START, *COLORS), strict=True)):
        at = 0.22 + 0.174 * col
        tab.text(
            at,
            0.73,
            f"+{x:,}" if x else "SFT",
            ha="center",
            color=color,
            weight="bold",
            fontsize=10.8,
        )
        for row, m in enumerate(starts):
            y = 0.55 - 0.205 * row
            if col == 0:
                tab.text(0, y, str(m), fontsize=11.4, va="center", weight="bold")
            diff = g[m, x][-1][1] - target
            tab.add_patch(
                Rectangle(
                    (at - 0.082, y - 0.095),
                    0.164,
                    0.19,
                    fc="#dff2e8" if diff >= 0 else "#f3f6f9",
                    ec="none",
                )
            )
            tab.text(
                at,
                y,
                f"{diff:+.1f}".replace("-", "−") if diff else "0.0",
                va="center",
                ha="center",
                weight="bold" if diff >= 0 else "normal",
                fontsize=11.4,
                color=INK,
            )


def graphic(points, metric, stem, label, baseline=512):
    g = {}
    for p in points:
        if p[metric] in ("", None):
            return False
        g.setdefault((int(p["m"]), int(p["x"])), []).append(
            (float(p["fraction"]), 100 * int(p[metric]) / N)
        )
    assert len(g) == 21 and all(
        len(c) == 3 and c[0][0] == 0 and c[-1][0] == 1 for c in g.values()
    )
    starts = sorted(m for m, x in g if not x and m < baseline)
    assert baseline in (128, 256, 512)
    ref = g[baseline, 0]
    target = ref[-1][1]
    # Keep panel area and type size fixed when the comparison needs only one row.
    height = 1 - 0.369 * (len(starts) == 2)
    fig = plt.figure(figsize=(16.9, 9.7 * height))
    fig.text(
        0.028,
        1 - 0.059 / height,
        f"{label} during SFT and GRPO",
        weight="bold",
        size=22,
    )
    fig.text(
        0.028,
        1 - 0.105 / height,
        f"ProverQA    /    150 development questions    /    Seed 73         •         {baseline} gold SFT reaches {target:.1f}% and stops at the vertical divider.",
        color=DIM,
        size=12.1,
    )
    legend = [
        Line2D(
            [],
            [],
            color=TARGET,
            lw=2.4,
            ls="--",
            marker="o",
            mec=TARGET,
            mfc="white",
            mew=1.5,
            ms=8,
            label=f"{baseline} gold SFT",
        ),
        Line2D(
            [],
            [],
            color=START,
            lw=2.4,
            marker="o",
            mec="white",
            ms=7,
            label="Smaller SFT start",
        ),
    ]
    for x, c, m in zip(GRID, COLORS, SYMBOLS, strict=True):
        legend.append(
            Line2D(
                [],
                [],
                color=c,
                lw=2.2,
                marker=m,
                mec="white",
                ms=8,
                label=f"+ {x:,} verdicts",
            )
        )
    fig.legend(
        handles=legend,
        loc="upper center",
        bbox_to_anchor=(0.5, 1 - 0.12 / height),
        ncol=6,
        frameon=False,
        handlelength=2.2,
        columnspacing=2.3,
        fontsize=11.45,
    )
    yhi = 96 if metric == "correct" else 66
    yt = [0, 20, 40, 60, 80] if metric == "correct" else [0, 15, 30, 45, 60]
    for idx, n in enumerate(starts):
        j, i = idx % 2, idx // 2
        x0 = 0.057 + 0.493 * j
        y0 = 1 - (0.461 + 0.369 * i) / height
        w = 0.267
        h = 0.224 / height
        ax = fig.add_axes((x0, y0, w, h))
        ax.set_facecolor("#f6f9fc")
        ax.set_xlim(-0.066, 2.066)
        ax.set_ylim(-0.055 * yhi, yhi)
        ax.set_axisbelow(True)
        ax.set_xticks([0, 0.5, 1, 1.5, 2], ["0%", "50%", "100%  |  0%", "50%", "100%"])
        ax.set_yticks(yt, [f"{y}%" for y in yt])
        ax.tick_params(length=0, labelsize=9.5, pad=6, colors=DIM)
        ax.grid(axis="y", c=GUIDE, lw=0.9)
        ax.spines[:].set_visible(False)
        ax.add_patch(
            Rectangle(
                (1, target), 1.066, yhi - target, fc="#dff2e8", ec="none", zorder=0
            )
        )
        ax.axvline(1, lw=1.35, color="#8a9bac")
        ax.set_title(
            f"{n} gold translations",
            weight="bold",
            fontsize=14,
            loc="left",
            pad=11,
            color=INK,
        )
        for at, title in [(0.5, "SFT"), (1.5, "GRPO")]:
            ax.text(
                at,
                -0.21,
                title,
                transform=ax.get_xaxis_transform(),
                ha="center",
                weight="bold",
                size=10.6,
                color=DIM,
            )

        def line(key, offset, color, marker, ax=ax, **kw):
            xx, yy = zip(*g[key], strict=True)
            ax.plot(
                [t + offset for t in xx], yy, color=color, marker=marker, lw=2.35, **kw
            )

        initial = g[n, 0]
        assert initial[0] == ref[0]
        line(
            (baseline, 0),
            0,
            TARGET,
            "o",
            ms=9.2,
            mec=TARGET,
            mew=1.65,
            mfc="white",
            ls=(0, (4, 3)),
            zorder=3,
        )
        line((n, 0), 0, START, "o", ms=6.8, mec="white", mew=0.8, zorder=5)
        for x, c, mark in zip(GRID, COLORS, SYMBOLS, strict=True):
            assert g[n, x][0][1] == initial[-1][1]
            line(
                (n, x),
                1,
                c,
                mark,
                ms=7.5,
                mec="white",
                mew=0.9,
                markevery=[1, 2],
                zorder=4,
            )
        table = fig.add_axes((x0 + w + 0.011, y0, 0.149, h))
        table.set_xlim(0, 1)
        table.set_ylim(0, 1)
        table.axis("off")
        for col, txt in zip(
            [0.016, 0.62, 0.878], ["Stage", "Half", "End"], strict=True
        ):
            table.text(
                col,
                0.948,
                txt,
                ha="left" if col < 0.5 else "center",
                size=10.3,
                weight="bold",
                color=DIM,
                va="center",
            )
        table.plot([0, 1], [0.875] * 2, color=GUIDE, lw=1)
        table.plot([0, 1], [0.584] * 2, color=GUIDE, lw=1)
        vals = [(f"{baseline} SFT", TARGET, ref), (f"{n} SFT", START, initial)] + [
            (f"+{x:,}", c, g[n, x]) for x, c in zip(GRID, COLORS, strict=True)
        ]
        for k, (name, c, points_here) in enumerate(vals):
            y = 0.797 - 0.137 * k - (0.046 if k >= 2 else 0)
            table.text(0.016, y, name, color=c, size=10.4, va="center", weight="bold")
            for pos, (_, v) in zip([0.62, 0.878], points_here[1:], strict=True):
                if k >= 2 and v >= target:
                    table.add_patch(
                        Rectangle(
                            (pos - 0.119, y - 0.057),
                            0.238,
                            0.114,
                            facecolor="#dff2e8",
                            edgecolor="none",
                        )
                    )
                table.text(
                    pos,
                    y,
                    f"{v:.1f}",
                    va="center",
                    ha="center",
                    weight="bold" if k >= 2 and v >= target else "normal",
                    color=INK,
                    size=10.4,
                )
    if len(starts) == 3:
        endpoints(fig, g, starts, baseline, target)
    fig.text(
        0.5,
        0.068 / height,
        "Percentage of each stage’s training compute",
        size=12.6,
        weight="bold",
        ha="center",
    )
    fig.text(
        0.5,
        0.026 / height,
        f"Each GRPO run starts at the smaller SFT endpoint. Green marks scores at or above the {baseline}-gold endpoint. Half and End are percentages.",
        size=10.7,
        color=DIM,
        ha="center",
    )
    for ext in ["png", "pdf"]:
        fig.savefig(ROOT / f"{stem}.{ext}", dpi=175, facecolor="white")
    plt.close(fig)
    shutil.copyfile(ROOT / f"{stem}.png", Path(f"{stem}.png"))
    shutil.copyfile(ROOT / f"{stem}.png", Path("paper/curves") / f"{stem}.png")
    return True


def main():
    pts = sheet(ROOT / "stages_points.csv")
    with plt.rc_context(
        {"text.color": INK, "font.family": "DejaVu Sans", "pdf.fonttype": 42}
    ):
        for baseline in [128, 256, 512]:
            for key, prefix, title in [
                ("correct", "accuracy", "Verdict accuracy"),
                ("faithful", "faithfulness", "Strict faithfulness"),
            ]:
                name = f"{prefix}_{baseline}"
                if not graphic(pts, key, name, title, baseline):
                    raise ValueError(f"Unreviewed values in {name}")
                print(name)


if __name__ == "__main__":
    main()
