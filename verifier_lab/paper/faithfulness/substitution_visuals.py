"""Paired English reader and the seed-73 grid at fixed C and R."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from supervision import substitution as ex

from . import solo, substitution_report
from .substitution import DEV, DS
from .substitution_diagnostics import echoed
from .substitution_paths import FIXED, ROOT
from .verdict_curve_scope import inspect


def reader(groups, table):
    base = solo.sources(DS)
    keys = {
        k: f"{r['seed']}-{r['m']}-{r['x']}"
        for k, r in table.items()
        if not r["pending"]
    }
    if not keys:
        print("The reader needs at least one fully reviewed endpoint.")
        return
    assert len(set(keys.values())) == len(keys)
    summary = [dict(table[k], key=v) for k, v in keys.items()]

    def bank(name):
        return {r["id"]: r for r in ex.lines(DEV / f"{name}.jsonl")}

    review, alignment, audit = map(bank, ("fol", "alignment", "audit"))
    questions = []
    for i, (uid, src) in enumerate(base.items()):
        outputs = {}
        for k, key in keys.items():
            row = groups[k][i]
            assert row["id"] == uid
            valid = row["prediction"] in solo.VALID
            scope = inspect(dict(row, valid=valid), src, review[uid], alignment[uid])
            result = {
                name: row[name]
                for name in ("text", "correct", "prediction", "reading", "reading_note")
            }
            outputs[key] = dict(
                result,
                echo=echoed(row)[1],
                instances=scope["instances"] if scope else 0,
            )
        questions.append(
            {
                "id": uid,
                "context": src["context"],
                "statement": src["statement"],
                "verdict": src["verdict"],
                "reference": solo.checks.fol(src),
                "revised": solo.checks.fol(review[uid]),
                "audit": audit[uid]["prediction"],
                "outputs": outputs,
            }
        )
    data = json.dumps(
        {"summary": summary, "questions": questions}, ensure_ascii=False
    ).replace("<", "\\u003c")
    template = Path(__file__).with_suffix(".html").read_text()
    assert template.count("__DATA__") == 1
    (ROOT / "review.html").write_text(template.replace("__DATA__", data))


def plot(table):
    ink = "#132d42"
    secondary = "#405d76"
    plt.rcParams.update(
        {"pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 11}
    )
    fig, axes = plt.subplots(1, 2, figsize=(13.1, 5.65))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.705, bottom=0.202, wspace=0.19)
    fig.text(
        0.035,
        0.904,
        "How much do additional verdict labels help?",
        weight="bold",
        size=19,
        color=ink,
    )
    fig.text(
        0.035,
        0.828,
        "ProverQA   /   150 development questions   /   Seed 73   /   Scores in percent",
        size=12,
        color=secondary,
    )
    columns = substitution_report.GRID
    for ax, name, label, color in zip(
        axes,
        ["correct", "faithful"],
        ["Verdict accuracy", "Strict faithfulness"],
        ["#175ea1", "#05765f"],
        strict=True,
    ):
        values = np.full((5, 5), np.nan)
        for r in table.values():
            if r["seed"] != 73 or r["x"] not in columns or r[name] is None:
                continue
            values[ex.GOLD.index(r["m"]), columns.index(r["x"])] = 100 * r[name] / 150
        seen = values[np.isfinite(values)]
        vmin = 5 * np.floor(min(seen) / 5) if len(seen) else 0
        vmax = max(vmin + 5, 5 * np.ceil(max(seen) / 5)) if len(seen) else 100
        cmap = LinearSegmentedColormap.from_list(
            name, ["#edf5fb" if name == "correct" else "#eaf5ef", color]
        )
        ax.set_facecolor("#f3f5f8")
        ax.imshow(values, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(label, loc="left", weight="bold", pad=12, color=ink)
        ax.set_xticks(range(5), ["SFT only", "256", "512", "1,024", "2,048"])
        ax.set_yticks(range(5), list(map(str, ex.GOLD)))
        ax.set_ylabel("Gold FOL examples", color=secondary)
        ax.set_xlabel("Additional verdict labels", color=secondary, labelpad=8)
        ax.tick_params(length=0, pad=7, labelcolor=ink)
        ax.spines[:].set_visible(False)
        for v in np.arange(0.5, 4):
            ax.axhline(v, color="white", lw=2)
            ax.axvline(v, color="white", lw=5 if v == 0.5 else 2)
        for (i, j), value in np.ndenumerate(values):
            if i == 4 and j > 0:
                continue
            style = {"va": "center", "ha": "center", "color": "#7890a1"}
            text = "…"
            if np.isfinite(value):
                text = f"{value:.1f}"
                style.update(
                    color="white" if (value - vmin) / (vmax - vmin) > 0.64 else ink,
                    weight="bold",
                )
            ax.text(j, i, text, **style)
        ax.text(
            2.5,
            4,
            "512 gold serves as an SFT reference",
            ha="center",
            va="center",
            color=secondary,
            fontsize=10,
        )
    fig.text(
        0.035,
        0.036,
        "Each SFT run uses 3.316 × 10¹⁵ estimated FLOPs. Each GRPO continuation adds 36 × 10¹⁵. Darker cells indicate higher scores within a panel.",
        color=secondary,
        size=10,
    )
    for ext in ["png", "pdf"]:
        fig.savefig(ROOT / f"curves.{ext}", dpi=160)
    plt.close(fig)


def main():
    assert FIXED, "Use FIXED_CR=1 for this report"
    groups = substitution_report.observations()
    table = {k: substitution_report.summarize(k, v) for k, v in groups.items()}
    reader(groups, table)
    plot(table)


if __name__ == "__main__":
    main()
