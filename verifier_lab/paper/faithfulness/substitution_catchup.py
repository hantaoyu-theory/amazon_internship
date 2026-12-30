"""Compare every smaller SFT start and verdict-only continuation to each larger SFT model."""

import csv
from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from supervision import substitution as ex
from supervision.substitution_fixed_sft import ROOT

from .binary import export_csv
from .substitution_report import DEV, GRID, MAIN

INK, DIM, GRIDLINE = "#142e43", "#486178", "#dbe3e9"
BAND, DASH = "#e5f4ec", "#182e40"
STYLES = {
    32: ("#135fa9", "o"),
    64: ("#c54c11", "D"),
    128: ("#007367", "^"),
    256: ("#753997", "s"),
}
MEASURES = ("correct", "faithful")
SIZES = ex.GOLD


def read_csv(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def comparisons(records):
    scores = {}
    for r in records:
        if int(r["pending"]):
            continue
        key = int(r["seed"]), int(r["m"]), int(r["x"])
        assert key not in scores and int(r["total"]) == DEV
        scores[key] = tuple(int(r[q]) for q in MEASURES)
    result = []
    for seed in ex.SEEDS:
        for m, n in sorted(combinations(SIZES, 2), key=lambda k: k[::-1]):
            if (seed, n, 0) not in scores:
                continue
            target_a, target_f = scores[seed, n, 0]
            for (s, g, x), (a, f) in sorted(scores.items()):
                if (s, g) != (seed, m):
                    continue
                result.append(
                    {
                        "seed": seed,
                        "n": n,
                        "m": m,
                        "x": x,
                        "main_grid": int(x in GRID),
                        "total": DEV,
                        "target_correct": target_a,
                        "target_faithful": target_f,
                        "correct": a,
                        "faithful": f,
                        "delta_correct": a - target_a,
                        "delta_faithful": f - target_f,
                        "delta_accuracy_pp": round(100 * (a - target_a) / DEV, 3),
                        "delta_faithfulness_pp": round(100 * (f - target_f) / DEV, 3),
                        "match_accuracy": int(a >= target_a),
                        "match_faithfulness": int(f >= target_f),
                        "match_both": int(a >= target_a and f >= target_f),
                    }
                )
    return result


def check_grid(rows):
    assert len(rows) == 50 and len({(r["m"], r["n"], r["x"]) for r in rows}) == 50
    expected = read_csv("grid_crossings.csv")
    assert len(expected) == 10
    for t in expected:
        group = [r for r in rows if (r["m"], r["n"]) == (int(t["m"]), int(t["n"]))]
        assert [r["x"] for r in group] == list(GRID)
        for field, score in zip(
            ["first_correct", "first_faithful", "first_joint"],
            ["match_accuracy", "match_faithfulness", "match_both"],
            strict=True,
        ):
            hits = [r["x"] for r in group if r[score]]
            assert t[field] == (str(hits[0]) if hits else "")
        assert [int(x) for x in t["joint_hits"].split()] == [
            r["x"] for r in group if r["match_both"]
        ]


def save(fig, name):
    for ext in ["png", "pdf"]:
        fig.savefig(ROOT / f"{name}.{ext}", dpi=170, facecolor="white")
    plt.close(fig)


def graph(rows):
    fig, axes = plt.subplots(2, 4, figsize=(16.2, 9.15))
    fig.subplots_adjust(
        left=0.099, right=0.98, top=0.743, bottom=0.264, hspace=0.385, wspace=0.108
    )
    fig.text(
        0.03,
        0.934,
        "Can verdict labels make up for fewer gold translations?",
        size=22,
        weight="bold",
    )
    fig.text(
        0.03,
        0.883,
        "ProverQA    /    150 development questions    /    Seed 73      •      Each column compares smaller training sets with one pure SFT baseline.",
        size=12.4,
        color=DIM,
    )
    keys = [
        Line2D(
            [],
            [],
            color=c,
            lw=2.4,
            marker=k,
            markersize=8,
            mec="white",
            label=f"{m} gold FOL",
        )
        for m, (c, k) in STYLES.items()
    ]
    keys += [
        Line2D([], [], color=DASH, lw=1.8, ls=(0, (4, 3)), label="Pure SFT target"),
        Line2D(
            [],
            [],
            color=INK,
            marker="o",
            ls="none",
            mfc="white",
            mew=1.7,
            ms=11,
            label="Both targets met",
        ),
    ]
    fig.legend(
        handles=keys,
        ncol=6,
        bbox_to_anchor=(0.5, 0.866),
        loc="upper center",
        frameon=False,
        columnspacing=2.1,
        handlelength=2.15,
        fontsize=11.4,
    )
    for j, n in enumerate(SIZES[1:]):
        subset = [r for r in rows if r["n"] == n]
        top = axes[0, j].get_position()
        mid = (top.x0 + top.x1) / 2
        fig.text(
            mid, 0.771, f"{n} gold translations", ha="center", weight="bold", size=14
        )
        for i, metric in enumerate(MEASURES):
            ax = axes[i, j]
            ax.set_xlim(-0.24, 4.24)
            lo, hi, ticks = (
                (28, 94, [30, 45, 60, 75, 90])
                if not i
                else (-5, 62, [0, 15, 30, 45, 60])
            )
            ax.set_ylim(lo, hi)
            target = 100 * subset[0]["target_" + metric] / DEV
            ax.axhspan(target, hi, color=BAND, zorder=0)
            ax.axhline(target, color=DASH, lw=1.55, ls=(0, (4, 3)), zorder=1.8)
            ax.text(
                0.96,
                0.095 if not i else 0.135,
                f"SFT  {target:.1f}%",
                transform=ax.transAxes,
                ha="right",
                va="center",
                size=10.7,
                weight="bold",
                color=INK,
                bbox={"fc": "white", "ec": "none", "pad": 1.2, "alpha": 0.95},
            )
            ax.set_axisbelow(True)
            ax.set_yticks(ticks, [f"{t}%" if not j else "" for t in ticks])
            ax.set_xticks(range(len(GRID)), [f"{x:,}" for x in GRID])
            ax.tick_params(length=0, pad=6, labelsize=10.6, colors=DIM)
            ax.grid(axis="y", color=GRIDLINE, linewidth=0.85)
            ax.spines[:].set_visible(False)
            if j == 0:
                ax.set_ylabel(
                    ("Verdict accuracy", "Strict faithfulness")[i],
                    labelpad=12,
                    weight="bold",
                    color=INK,
                    size=12.6,
                )
            for m in [k for k in STYLES if k < n]:
                data = [r for r in subset if r["m"] == m]
                cx, marker = STYLES[m]
                yy = [100 * r[metric] / DEV for r in data]
                ax.plot(
                    range(5),
                    yy,
                    color=cx,
                    lw=2.0,
                    marker=marker,
                    ms=7.35,
                    mec="white",
                    mew=1.05,
                    zorder=3,
                )
                for u, r in enumerate(data):
                    if r["match_both"]:
                        ax.scatter(
                            [u],
                            [yy[u]],
                            s=159,
                            facecolor="none",
                            edgecolor=INK,
                            linewidth=1.45,
                            zorder=6,
                        )
            ax.spines["bottom"].set_visible(True)
            ax.spines["bottom"].set_color(GRIDLINE)
        hits = [
            (m, [r["x"] for r in subset if r["m"] == m and r["match_both"]])
            for m in STYLES
            if m < n
        ]
        filtered = [(m, xs) for m, xs in hits if xs]
        if filtered:
            m, xs = filtered[0]
            text = f"{m} gold + " + " or ".join(f"{x:,}" for x in xs)
            color = STYLES[m][0]
        else:
            text, color = "No tested budget", DIM
        fig.text(mid, 0.125, text, ha="center", color=color, size=11.8, weight="bold")
    fig.text(
        0.54,
        0.189,
        "Distinct verdict labels used for GRPO",
        ha="center",
        size=12.4,
        weight="bold",
    )
    fig.text(0.03, 0.125, "Met both", weight="bold", size=11.7)
    fig.text(
        0.03,
        0.067,
        "Green shading marks scores at or above the pure SFT baseline. A ring means the same model met both the accuracy and the faithfulness target.",
        color=DIM,
        size=10.8,
    )
    fig.text(
        0.03,
        0.03,
        "At zero verdicts the student has only received SFT. Each positive budget starts from the same SFT model for that color and uses the same extra GRPO compute.",
        color=DIM,
        size=10.8,
    )
    save(fig, "catchup")


def gap_figure(records, mode):
    grid = mode == "grid"
    repeated = mode == "repeat"
    extra = mode == "extra"
    assert sum((grid, repeated, extra)) == 1
    if grid:
        name = "catchup_gaps"
        caption = "How far is each model from pure SFT?"
        xs = GRID
        pairs = [(MAIN, n, m) for n in SIZES for m in SIZES if m < n]
        source = "Seed 73"
    elif extra:
        name = "catchup_extra"
        caption = "How do the extra verdict budgets compare?"
        xs = sorted(
            {r["x"] for r in records if r["seed"] == MAIN and not r["main_grid"]}
        )
        if not xs:
            return
        pairs = sorted(
            {
                (MAIN, r["n"], r["m"])
                for r in records
                if r["seed"] == MAIN and r["x"] in xs
            }
        )
        source = "Seed 73   /   Exploratory budgets"
    else:
        name = "catchup_repeats"
        caption = "Does the same label budget catch up across seeds?"
        xs = GRID
        # Compare only against an SFT endpoint from the very same seed.
        combos = {
            (r["n"], r["m"], r["x"])
            for r in records
            if r["seed"] != MAIN and r["x"] > 0
        }
        if not combos:
            return
        pairs = [
            (s, n, m)
            for n, m in sorted({(n, m) for n, m, x in combos})
            for s in ex.SEEDS
            if any(
                r["seed"] == s and r["m"] == m and r["n"] == n and r["x"]
                for r in records
            )
        ]
        source = "Within-seed comparisons"
    by_key = {(r["seed"], r["n"], r["m"], r["x"]): r for r in records}
    labels = [
        ("Neither", "#eff3f7", "#39546b"),
        ("Accuracy only", "#d9eafc", "#154e82"),
        ("Faithfulness only", "#f7e3bf", "#764000"),
        ("Both targets", "#006c58", "white"),
    ]

    def kind(r):
        return r["match_accuracy"] + 2 * r["match_faithfulness"]

    shown = {
        kind(r)
        for r in records
        if (r["seed"], r["n"], r["m"]) in pairs and r["x"] in xs
    }
    gap = 0.14
    groups = [(s, n, m) for s, n, m in pairs]
    yy = []
    y = 0.5
    for i, (s, n, m) in enumerate(groups):
        if i and (n != groups[i - 1][1] or (repeated and m != groups[i - 1][2])):
            y += gap
        yy.append(y)
        y += 1
    low = yy[-1] + 0.5
    height = 3.31 + 0.468 * low
    fig = plt.figure(figsize=(13.15, height))
    ax = fig.add_axes([0.027, 0.69 / height, 0.95, (height - 3.1) / height])
    ax.set_xlim(-2.02 if repeated else -1.78, 5)
    ax.set_ylim(low, 0)
    ax.axis("off")
    ax.text(
        0,
        1 + 1.88 / (height - 3.1),
        caption,
        transform=ax.transAxes,
        size=19,
        weight="bold",
        va="center",
    )
    ax.text(
        0,
        1 + 1.45 / (height - 3.1),
        f"ProverQA   /   {source}   /   Each cell shows the difference in correct verdicts and faithful translations out of 150.",
        transform=ax.transAxes,
        size=11.35,
        color=DIM,
        va="center",
    )
    ax.text(
        0,
        1 + 1.05 / (height - 3.1),
        "Correct  /  Faithful",
        transform=ax.transAxes,
        weight="bold",
        size=11,
        va="center",
    )
    offset = 0.198
    for j, (label, fc, fg) in enumerate(labels):
        if j not in shown:
            continue
        ax.text(
            offset,
            1 + 1.05 / (height - 3.1),
            " " + label + " ",
            transform=ax.transAxes,
            size=10.4,
            va="center",
            color=fg,
            weight="bold",
            bbox={"facecolor": fc, "edgecolor": "none", "pad": 4},
        )
        offset += 0.152
    ax.text(
        2.5,
        -0.6 / 0.468,
        "Distinct GRPO verdict labels",
        ha="center",
        color=DIM,
        weight="bold",
        size=11.6,
    )
    count = len(xs)
    w = 5 / count
    ax.text(
        -1.72 if repeated else -1.33,
        -0.24 / 0.468,
        "SFT target",
        size=11,
        weight="bold",
        ha="center",
    )
    ax.text(
        -1.04 if repeated else -0.44,
        -0.24 / 0.468,
        "Start",
        size=11,
        weight="bold",
        ha="center",
    )
    if repeated:
        ax.text(-0.34, -0.24 / 0.468, "Seed", size=11, weight="bold", ha="center")
    for k, x in enumerate(xs):
        ax.text(
            (k + 0.5) * w,
            -0.24 / 0.468,
            f"{x:,}",
            ha="center",
            size=11.6,
            weight="bold",
        )

    def delta(v):
        return "0" if not v else f"{v:+d}".replace("-", "−")

    for i, (s, n, m) in enumerate(groups):
        y = yy[i]
        if i == 0 or n != groups[i - 1][1]:
            j = max(t for t, r in enumerate(groups) if r[1] == n)
            ax.text(
                -1.72 if repeated else -1.33,
                (y + yy[j]) / 2,
                f"{n} gold",
                ha="center",
                va="center",
                size=11.6,
                weight="bold",
            )
        if not repeated or i == 0 or (n, m) != groups[i - 1][1:]:
            j = max(t for t, r in enumerate(groups) if r[1:] == (n, m))
            ax.text(
                -1.04 if repeated else -0.44,
                (y + yy[j]) / 2,
                f"{m} gold",
                ha="center",
                va="center",
                color=STYLES[m][0],
                size=11,
                weight="bold",
            )
        if repeated:
            ax.text(-0.34, y, str(s), ha="center", va="center", color=DIM, size=10.8)
        if i and n != groups[i - 1][1]:
            ax.plot([ax.get_xlim()[0], 5], [y - 0.5 - gap / 2] * 2, lw=0.9, c=GRIDLINE)
        for k, x in enumerate(xs):
            r = by_key.get((s, n, m, x))
            if not r or (repeated and x and (n, m, x) not in combos):
                ax.text(
                    (k + 0.5) * w, y, "—", color="#a1afba", va="center", ha="center"
                )
                continue
            _, bg, fg = labels[kind(r)]
            ax.add_patch(
                plt.Rectangle((k * w + 0.012, y - 0.46), w - 0.024, 0.92, facecolor=bg)
            )
            ax.text(
                (k + 0.5) * w,
                y,
                f"{delta(r['delta_correct'])}  /  {delta(r['delta_faithful'])}",
                ha="center",
                va="center",
                color=fg,
                weight="bold" if kind(r) == 3 else "normal",
                size=11.3,
            )
    footer = (
        "Comparisons use only available repeat settings and the corresponding SFT targets. Dashes indicate unavailable comparisons."
        if repeated
        else "A positive number beats the pure SFT target. Zero is a tie. Both counts must tie or beat the target at the same checkpoint."
    )
    fig.text(0.028, 0.26 / height, footer, size=10.9, color=DIM)
    save(fig, name)


def main():
    data = comparisons(read_csv("summary.csv"))
    initials = comparisons(read_csv("initial_summary.csv"))
    rows = [r for r in data if r["seed"] == MAIN and r["main_grid"]]
    assert rows == initials
    check_grid(rows)
    export_csv(ROOT / "catchup.csv", data)
    with plt.rc_context(
        {"font.family": "DejaVu Sans", "pdf.fonttype": 42, "text.color": INK}
    ):
        graph(rows)
        for mode in ["grid", "repeat", "extra"]:
            gap_figure(data, mode)
    print(
        len(rows),
        "grid comparisons,",
        sum(r["match_both"] for r in rows),
        "joint hits,",
        len(data),
        "comparisons overall",
    )


if __name__ == "__main__":
    main()
