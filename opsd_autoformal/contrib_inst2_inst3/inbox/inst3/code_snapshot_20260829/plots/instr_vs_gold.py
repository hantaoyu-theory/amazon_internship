#!/usr/bin/env python3
"""
Two barplots: does the BEST single instruction privilege beat the GOLD privilege?
Panel A = ProverQA (4B teacher), Panel B = ProofWriter (8B teacher).
y = Delta pass^4 over the no-privilege (base) distillation run.

Colors are categorical slots 1-2 of the validated default palette (blue/orange);
validated with scripts/validate_palette.js --mode light: all six checks PASS
(adjacent CVD dE 24.7 protan vs >=8 target, normal-vision 33.6 vs >=15 floor).
Text wears ink tokens, never the series color. One axis, zero baseline, recessive grid.

TEXT_SCALE scales every font size together (1.5 = the requested 1.5x). The figure is
widened/heightened with it so bigger type does not collide; the winning-instruction
name sits above its bar's value label rather than floating inside the plot area.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

TEXT_SCALE = 1.5
S = lambda pt: pt * TEXT_SCALE

# ---- validated palette tokens (light mode) --------------------------------------
GOLD   = "#2a78d6"   # categorical slot 1 (blue)   -> Gold privilege
INSTR  = "#eb6834"   # categorical slot 2 (orange) -> Best instruction privilege
SURFACE      = "#fcfcfb"
INK_PRIMARY  = "#0b0b0b"
INK_SECOND   = "#52514e"
GRID         = "#e6e5e1"

# ---- data (Delta pass^4 over base, from tab:indomain-p4) ------------------------
PANELS = [
    ("ProverQA", "Qwen3-4B teacher", {
        "CD":   (14.7,  6.8, "+Unpars"),
        "OPCD": ( 8.8, 13.1, "+Coref"),
    }),
    ("ProofWriter", "Qwen3-8B teacher", {
        "CD":   (-2.3,  0.3, "+Unpars"),
        "OPCD": (-3.0,  2.8, r"+$\forall$-drop"),
    }),
]

fig, axes = plt.subplots(1, 2, figsize=(9.6 * 1.28, 4.2 * 1.34), facecolor=SURFACE)
BARW = 0.30
GAP  = 0.035

for ax, (dset, teacher, rows) in zip(axes, PANELS):
    ax.set_facecolor(SURFACE)
    algos = list(rows)
    xs = range(len(algos))
    gold_vals  = [rows[a][0] for a in algos]
    instr_vals = [rows[a][1] for a in algos]
    instr_name = [rows[a][2] for a in algos]

    b1 = ax.bar([x - BARW/2 - GAP for x in xs], gold_vals,  BARW, color=GOLD,  label="+Gold", zorder=3)
    b2 = ax.bar([x + BARW/2 + GAP for x in xs], instr_vals, BARW, color=INSTR, label="Best instruction", zorder=3)

    # reference line at the Gold-CD level: the bar the best instruction has to clear
    gold_cd = rows["CD"][0]
    ax.axhline(gold_cd, color=GOLD, lw=1.4, ls=(0, (4, 3)), alpha=0.55, zorder=2)

    # value labels on every mark (only 4 marks per panel)
    for bars, vals in ((b1, gold_vals), (b2, instr_vals)):
        for r, v in zip(bars, vals):
            ax.annotate(f"{v:+.1f}", xy=(r.get_x() + r.get_width()/2, v),
                        xytext=(0, 7 if v >= 0 else -S(15)), textcoords="offset points",
                        ha="center", fontsize=S(9.5), color=INK_PRIMARY,
                        fontweight="bold", zorder=4)
    # which instruction won -> above its own value label (all orange bars are positive)
    for x, nm, v in zip(xs, instr_name, instr_vals):
        ax.annotate(nm, xy=(x + BARW/2 + GAP, v),
                    xytext=(0, 7 + S(11)), textcoords="offset points",
                    ha="center", fontsize=S(8), color=INK_SECOND, zorder=4)

    ax.axhline(0, color=INK_SECOND, lw=1.1, zorder=3)
    ax.set_xticks(list(xs)); ax.set_xticklabels(algos, fontsize=S(11), color=INK_PRIMARY)
    ax.tick_params(axis="x", length=0, pad=10)
    ax.set_title(dset, fontsize=S(12.5), color=INK_PRIMARY, pad=S(15),
                 loc="left", fontweight="bold")
    ax.annotate(teacher, xy=(0, 1.015), xycoords="axes fraction",
                fontsize=S(9), color=INK_SECOND, ha="left", va="bottom")
    ax.yaxis.grid(True, color=GRID, lw=0.9, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.tick_params(axis="y", colors=INK_SECOND, labelsize=S(9), length=0)
    ax.set_xlim(-0.6, 1.6)

axes[0].set_ylabel(r"$\Delta$ pass$^4$ over base", fontsize=S(10.5), color=INK_SECOND)
axes[0].set_ylim(-1.5, 20.5)
axes[1].set_ylim(-6.0, 6.2)

h, l = axes[0].get_legend_handles_labels()
# the dashed rule gets a legend entry rather than in-plot text: at 1.5x type the text
# collided with the winning-instruction label above the OPCD bar.
h.append(Line2D([0], [0], color=GOLD, lw=1.4, ls=(0, (4, 3)), alpha=0.55))
l.append("+Gold (CD) level")
fig.legend(h, l, loc="upper right", bbox_to_anchor=(0.995, 1.015), ncol=3,
           frameon=False, fontsize=S(10), labelcolor=INK_PRIMARY,
           handlelength=1.6, columnspacing=1.6)

fig.tight_layout(rect=(0, 0.02, 1, 0.90))
for ext in ("png", "pdf"):
    fig.savefig(f"/home/ubuntu/hantaoyu/plots/instr_vs_gold.{ext}", dpi=200,
                facecolor=SURFACE, bbox_inches="tight")
print(f"wrote instr_vs_gold.png / .pdf  (TEXT_SCALE={TEXT_SCALE})")
