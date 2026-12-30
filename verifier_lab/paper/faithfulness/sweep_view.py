"""Render an offline question reader and plots from the audited 192-question sweep."""

import argparse
import json
from pathlib import Path

from . import sweep
from . import verify_clean as verify

ROOT = sweep.ROOT
SETS = ("all", *sweep.SETS)
METRICS = {
    "correct": "Correct verdict",
    "faithful": "Faithful to English",
    "equivalent": "Passed Z3",
}


def inputs(preview):
    if not preview:
        meta = verify.read(ROOT / "training.json")
        info = meta["grpo"]
        assert [x["epoch"] for x in info] == list(range(1, 7))
    else:
        info = [
            verify.read(ROOT / f"e{e}" / "audit.json")
            for e in range(1, 7)
            if (ROOT / f"e{e}" / "audit.json").exists()
        ]
    scores, review = sweep.review_available(preview)
    arms = []
    for row in info:
        e = row["epoch"]
        tag = "after" + str(e)
        if tag not in scores or "before" + str(e) not in scores:
            continue
        arms.append(
            {"tag": tag, "epoch": e, "share": row["share"], "groups": row["groups"]}
        )
    arms.append({"tag": "sft", "share": 1.0})
    for a in arms:
        a["scores"] = {ds: sweep.counts(scores[a["tag"]], ds) for ds in SETS}
    if not preview:
        checks = verify.read(ROOT / "comparison.json")
        assert review == checks["review"]
        assert sweep.table(scores) == checks["counts"]
    return arms, scores, [r for r in info if "after" + str(r["epoch"]) in scores]


def reader(path, arms, scores):
    sources = {}
    versions = []
    indices = {}
    by_tag = {}
    for tag, rows in scores.items():
        by_tag[tag] = {}
        for k, r in rows.items():
            source = {
                f: r[f]
                for f in (
                    "dataset",
                    "context",
                    "statement",
                    "verdict",
                    "cleaned_reference",
                )
            }
            assert sources.setdefault(k, source) == source
            identity = (k, r["text_sha256"])
            if identity not in indices:
                indices[identity] = len(versions)
                versions.append(
                    {
                        f: r[f]
                        for f in (
                            "text",
                            "cleaned_output",
                            "prediction",
                            "correct",
                            "faithful",
                            "reading",
                            "reading_note",
                            "equivalent",
                        )
                    }
                )
            by_tag[tag][k] = indices[identity]
    data = json.dumps(
        {"source": sources, "versions": versions, "map": by_tag, "arms": arms},
        ensure_ascii=False,
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    template = Path(__file__).with_name("sweep.html").read_text()
    assert template.count("__DATA__") == 1
    path.write_text(template.replace("__DATA__", data))


def figure(folder, arms, scores):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update(
        {
            "font.size": 11,
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
        }
    )
    ink, sub, grid, after, before, control = (
        "#163044",
        "#4e677d",
        "#dbe4e7",
        "#087469",
        "#788b99",
        "#1957a0",
    )
    fig, axs = plt.subplots(1, 3, figsize=(15.2, 6.6))
    fig.subplots_adjust(left=0.052, right=0.975, top=0.706, bottom=0.285, wspace=0.23)
    fig.text(
        0.038,
        0.904,
        "How much of the training budget should go to SFT?",
        fontsize=22,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.039,
        0.838,
        "192 training questions   /   96 development questions   /   Qwen3-1.7B   /   Seed 73   /   4.8 × 10¹⁵ target FLOPs",
        color=sub,
        fontsize=12,
    )
    rate = arms[0].get("initial_lr")
    label = f"SFT + GRPO at {rate}" if rate else "SFT + GRPO at full budget"
    handles = [
        Line2D(
            [0], [0], color=after, lw=2.7, marker="o", label=label
        ),
        Line2D(
            [0],
            [0],
            color=control,
            marker="D",
            lw=0,
            label="Continued SFT at full budget",
        ),
        Line2D(
            [0],
            [0],
            color=before,
            marker="s",
            mfc="white",
            ls="--",
            label="SFT at the switch, before GRPO",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.032, 0.793),
        frameon=False,
        ncol=3,
        columnspacing=2,
        fontsize=11,
        labelcolor=ink,
    )
    epochs = [v["epoch"] for v in arms[:-1]]
    xs = np.array([100 * v["share"] for v in arms[:-1]])
    for ax, (metric, title) in zip(axs, METRICS.items(), strict=True):
        ax.set_title(title, fontsize=14, weight="bold", color=ink, pad=13, loc="left")
        pre = [sweep.counts(scores[f"before{e}"], "all")[metric] for e in epochs]
        final = [x["scores"]["all"][metric] for x in arms[:-1]]
        baseline = arms[-1]["scores"]["all"][metric]
        vals = pre + final + [baseline]
        lo, hi = min(vals), max(vals)
        gap = max(1, (hi - lo) / 8)
        ax.set_xlim(9, 106)
        ax.set_ylim(max(0, lo - gap * 1.35), min(98, hi + gap * 2.4))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=grid)
        ax.spines["bottom"].set_color(grid)
        ax.tick_params(axis="both", labelcolor=sub, length=0, pad=7, labelsize=10)
        ax.set_xticks([*xs, 100], [str(round(v)) + "%" for v in [*xs, 100]])
        ax.plot(
            xs,
            pre,
            color=before,
            marker="s",
            ms=9,
            mfc="white",
            mew=1.4,
            ls="--",
            lw=1.6,
            zorder=2,
        )
        ax.plot(
            xs,
            final,
            color=after,
            marker="o",
            ms=7,
            markeredgecolor="white",
            lw=2.5,
            zorder=3,
        )
        ax.plot(
            [100],
            [baseline],
            marker="D",
            ms=8,
            color=control,
            markeredgecolor="white",
            zorder=4,
        )
        for x, y, start in zip(
            [*xs, 100], final + [baseline], pre + [baseline], strict=True
        ):
            ax.annotate(
                str(y),
                (x, y),
                xytext=(0, -17 if y < start else 10),
                textcoords="offset points",
                ha="center",
                color=control if x == 100 else after,
                fontsize=10,
                weight="bold",
                bbox={"fc": "white", "ec": "none", "alpha": 0.88, "pad": 0.4},
            )
    fig.text(
        0.505,
        0.172,
        "SFT share of total estimated model FLOPs",
        ha="center",
        color=ink,
        fontsize=13,
        weight="bold",
    )
    fig.text(
        0.038,
        0.093,
        "Labels show final scores out of 96. Each dataset contributes 32 questions. Gray squares show scores before spending the GRPO budget.",
        fontsize=10.7,
        color=sub,
    )
    fig.text(
        0.038,
        0.047,
        "Faithfulness comes from AI review against the English. Z3 checks each premise and the query against the gold formulas.",
        fontsize=10.7,
        color=sub,
    )
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"allocation.{ext}", dpi=165, facecolor="white")
    plt.close(fig)


def signal_figure(folder, info):
    import matplotlib.pyplot as plt
    import numpy as np

    ink, sub, grid = "#163044", "#4e677d", "#dbe4e7"
    fig, axs = plt.subplots(1, 2, figsize=(15.2, 6.6))
    fig.subplots_adjust(left=0.115, right=0.97, top=0.666, bottom=0.235, wspace=0.14)
    fig.text(
        0.038,
        0.904,
        "Which training questions give GRPO a learning signal?",
        fontsize=22,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.039,
        0.835,
        "192 gold translations   /   64 per dataset   /   Four rollouts per visit   /   Qwen3-1.7B   /   Seed 73",
        color=sub,
        fontsize=12,
    )
    y = np.arange(len(info))
    labels = [f"{r['epoch']} SFT epoch" + ("s" if r["epoch"] > 1 else "") for r in info]
    costs = []
    questions = []
    for r in info:
        zero = r["zero_advantage_flops"]
        costs.append(
            [
                100 * x / r["total_flops"]
                for x in (r["sft_flops"], zero, r["grpo_flops"] - zero)
            ]
        )
        questions.append([r["groups"][ds]["unique_mixed"] for ds in sweep.SETS])
        assert sum(questions[-1]) == r["groups"]["all"]["unique_mixed"]
    series = [
        (
            "Share of total model FLOPs",
            costs,
            ("SFT", "Uniform rewards", "Mixed rewards"),
            ("#1957a0", "#f1c272", "#087469"),
        ),
        (
            "Distinct questions with mixed rewards",
            questions,
            ("ProverQA", "ProofWriter", "ProntoQA"),
            ("#73449a", "#3d7494", "#b6d6e0"),
        ),
    ]
    for col, (title, data, legend, colors) in enumerate(series):
        ax = axs[col]
        ax.set_title(title, loc="left", weight="bold", fontsize=14, color=ink, pad=45)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=grid)
        ax.spines["bottom"].set_visible(False)
        ax.set_ylim(len(info) - 0.45, -0.55)
        ax.set_yticks(y, labels if col == 0 else [""] * len(info))
        ax.tick_params(axis="both", labelcolor=sub, length=0, pad=8, labelsize=10.5)
        if col == 0:
            ax.set_xticks(np.arange(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)])
            ax.set_xlim(0, 100)
        else:
            ax.set_xticks(np.arange(0, 81, 20))
            ax.set_xlim(0, 86)
        left = np.zeros(len(info))
        for name, vs, color in zip(legend, np.transpose(data), colors, strict=True):
            ax.barh(y, vs, height=0.65, left=left, label=name, color=color)
            for j, v in enumerate(vs):
                if v >= (7 if col == 0 else 5):
                    label = f"{v:.0f}%" if col == 0 else str(v)
                    ax.text(
                        left[j] + v / 2,
                        j,
                        label,
                        va="center",
                        ha="center",
                        weight="bold",
                        color=ink if color in ("#b6d6e0", "#f1c272") else "white",
                        fontsize=10,
                    )
            left += vs
        if col:
            for j, v in enumerate(left):
                ax.text(
                    v + 1,
                    j,
                    str(int(v)),
                    va="center",
                    color=ink,
                    weight="bold",
                    fontsize=11,
                )
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0, 1.01),
            frameon=False,
            ncol=3,
            borderaxespad=0,
            handlelength=1.2,
            handletextpad=0.45,
            columnspacing=1.3,
            fontsize=10.5,
            labelcolor=sub,
        )
    fig.text(
        0.038,
        0.094,
        "Uniform groups have four passes or four failures. They cost rollout FLOPs but give zero advantage. Mixed groups also incur scoring and update costs.",
        fontsize=10.6,
        color=sub,
    )
    fig.text(
        0.038,
        0.048,
        "The right panel counts a question once if any visit produced both rewards. The number of visits varies with the remaining budget and cost per visit.",
        fontsize=10.6,
        color=sub,
    )
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"signal.{ext}", dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    arms, scores, info = inputs(args.preview)
    dest = ROOT / "preview" if args.preview else ROOT
    dest.mkdir(exist_ok=True)
    reader(dest / "review.html", arms, scores)
    figure(dest, arms, scores)
    signal_figure(dest, info)
