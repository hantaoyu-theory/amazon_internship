#!/usr/bin/env python3
"""thesis_barplot_3col: DELTA-over-base view (restructured to match the 2026-09-03 layout).
2x3 grid. Columns: Qwen3-4B | Qwen3-8B | Olmo3-32B (students Qwen3-1.7B / Olmo3-7B).
Rows: in-domain / OOD transfer. Bars DIVERGE from a base (zero) reference line:
Gold (grey) and matched instruction (tan) = pass^4 improvement over the no-privilege base.
Gold numbers are green(+)/red(-); instruction numbers are dark. Values from results/errorbars/_summary.json."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, json
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
plt.rcParams["font.family"] = "STIXGeneral"; plt.rcParams["mathtext.fontset"] = "stix"

GOLD, GOLD_EC = "#8A8D91", "#5f6368"
INSTR, INSTR_EC = "#F5C518", "#B8901A"
BASE_LC = "#C2C7CC"
GREEN, RED, DARK = "#2F9E44", "#E03131", "#333333"
MATCHED = {"ProverQA": "coref", "ProofWriter": "fadrop", "ProntoQA": "unpars"}
ABBR = {"ProverQA": "PR", "ProofWriter": "PW", "ProntoQA": "PT"}

S = json.load(open("results/errorbars/_summary.json"))
def teach(c):
    for t in ("4b", "8b", "32b"):
        if f"seeing_{t}_" in c: return t
def priv(c):
    if "gold" in c: return "gold"
    for k, v in (("base_coref", "coref"), ("base_fadrop", "fadrop"), ("base_syntax", "unpars"),
                 ("base_fascope", "fascope"), ("base_xor", "xor")):
        if k in c: return v
    return "base"
IDX = {(teach(e["cell"]), e["train_ds"], e["target"], priv(e["cell"])): e for e in S}
# In-domain Qwen (4B/8B) bars use the SAME cache as Table 5 (Vampire pass^4; ProntoQA under CWA), so
# the figure and Table 5 are identical. Olmo in-domain and all OOD cells keep the bootstrap _summary
# means (error bars come from _summary throughout). Differences elsewhere are <=0.4 pp.
_V = json.load(open("results/qwen3_indomain_p4_vampire.json"))
_C = json.load(open("results/qwen3_indomain_p4_prontoCWA_full.json"))
_PKEY = {"gold": "gold", "coref": "base_coref", "fadrop": "base_fadrop", "unpars": "base_syntax",
         "fascope": "base_fascope", "xor": "base_xor", "base": "base"}
for (_t, _tr, _tg, _p), _e in IDX.items():
    if _t in ("4b", "8b") and _tr == _tg:  # in-domain Qwen cells only
        _k = f"ProntoQA|{_t}|{_PKEY[_p]}|opd" if _tg == "ProntoQA" else f"{_tg}|{_t}|{_PKEY[_p]}|opd"
        _src = _C.get(_k, {}).get("cwa_pass4") if _tg == "ProntoQA" else _V.get(_k, {}).get("vamp_pass4")
        if _src is not None: _e["mean"] = _src
def m(t, tr, tg, p): return IDX[(t, tr, tg, p)]["mean"]
def dlt(t, tr, tg, p): return round(round(m(t, tr, tg, p), 1) - round(m(t, tr, tg, "base"), 1), 1)  # round-then-subtract (matches deck/screenshot)
def se(t, tr, tg, p): return IDX[(t, tr, tg, p)]["se"]
def dse(t, tr, tg, p): return float(np.hypot(se(t, tr, tg, p), se(t, tr, tg, "base")))  # +/-1 SE of the (priv - base) improvement, over the 8-sample eval

QIN = [(d, d) for d in ("ProverQA", "ProofWriter", "ProntoQA")]
OIN = [(d, d) for d in ("ProverQA", "ProofWriter")]
QOOD = [("ProverQA", "ProofWriter"), ("ProofWriter", "ProverQA"), ("ProntoQA", "ProverQA")]
OOOD = [("ProofWriter", "ProverQA"), ("ProverQA", "ProofWriter")]
COLS = [("4b", "Qwen3-4B", "→ Qwen3-1.7B", QIN, QOOD),
        ("8b", "Qwen3-8B", "→ Qwen3-1.7B", QIN, QOOD),
        ("32b", "Olmo3-32B", "→ Olmo3-7B", OIN, OOOD)]

W, O = 0.30, 0.225
FS_NUM, FS_CAT = 78, 69
EKW = dict(ecolor="#333333", elinewidth=2.6, capsize=10, capthick=2.6, zorder=6)  # +/-1 SE whiskers
YIN, YOOD = (-20.0, 32.0), (-33.0, 15.0)         # extra bottom room so the large -delta numbers clear the dataset names
LAB_IN, LAB_OOD = -15.0, -28.0                   # dataset-name label y (below where the big negative numbers hang)
TICKS_IN, TICKS_OOD = [-10, 0, 10, 20, 30], [-30, -20, -10, 0, 10]

def numcol(v):  # magnitude coloring: >=5 green, <=-5 red, else black
    return GREEN if v >= 5 else (RED if v <= -5 else DARK)

def put(ax, x, d, s, color):  # place number just beyond the +/-1 SE whisker
    if d >= 0:
        ax.annotate(f"{d:+.1f}", (x, d + s), ha="center", va="bottom", xytext=(0, 8),
                    textcoords="offset points", fontsize=FS_NUM, color=color, zorder=9, clip_on=False)
    else:
        ax.annotate(f"{d:+.1f}", (x, d - s), ha="center", va="top", xytext=(0, -8),
                    textcoords="offset points", fontsize=FS_NUM, color=color, zorder=9, clip_on=False)

def panel(ax, t, pairs, ylim, lab_y, show_y=False, yticks=None):
    ax.axhline(0, color=BASE_LC, lw=4.0, zorder=1)
    for i, (tr, tg) in enumerate(pairs):
        dg = dlt(t, tr, tg, "gold"); di = dlt(t, tr, tg, MATCHED[tr])
        sg = dse(t, tr, tg, "gold"); si = dse(t, tr, tg, MATCHED[tr])
        ax.bar(i - O, dg, W, color=GOLD, edgecolor=GOLD_EC, lw=1.0, zorder=3, yerr=sg, error_kw=EKW)
        ax.bar(i + O, di, W, color=INSTR, edgecolor=INSTR_EC, lw=1.0, zorder=3, yerr=si, error_kw=EKW)
        put(ax, i - O, dg, sg, numcol(dg))
        put(ax, i + O, di, si, numcol(di))
        lab = ABBR[tr] if tr == tg else f"{ABBR[tr]}→{ABBR[tg]}"
        ax.text(i, lab_y, lab, ha="center", va="top", fontsize=FS_CAT, color="#222", zorder=5)
    ax.set_xlim(-0.62, len(pairs) - 0.38); ax.set_ylim(*ylim)
    ax.set_xticks([])
    for sp in ("top", "right", "bottom"): ax.spines[sp].set_visible(False)
    if show_y:
        ax.spines["left"].set_visible(True); ax.spines["left"].set_linewidth(2.2); ax.spines["left"].set_color("#555")
        ax.set_yticks(yticks); ax.tick_params(axis="y", length=9, width=2.2, labelsize=42, colors="#333")
        ax.set_ylabel(r"$\Delta$ pass$^4$", fontsize=48)
    else:
        ax.set_yticks([]); ax.spines["left"].set_visible(False)

fig, axes = plt.subplots(2, 3, figsize=(72, 17.5))
for j, (t, tn, sn, inp, oodp) in enumerate(COLS):
    panel(axes[0][j], t, inp, YIN, LAB_IN, show_y=(j == 0), yticks=TICKS_IN)
    panel(axes[1][j], t, oodp, YOOD, LAB_OOD, show_y=(j == 0), yticks=TICKS_OOD)

fig.subplots_adjust(left=0.085, right=0.995, top=0.86, bottom=0.185, wspace=0.10, hspace=0.34)
cx = [(axes[0][j].get_position().x0 + axes[0][j].get_position().x1) / 2 for j in range(3)]
for j, (t, tn, sn, inp, oodp) in enumerate(COLS):
    fig.text(cx[j], 0.905, f"{tn} {sn}", ha="center", va="center", fontsize=84, fontweight="bold")
ry = [(axes[i][0].get_position().y0 + axes[i][0].get_position().y1) / 2 for i in range(2)]
fig.text(0.030, ry[0], "In-domain", rotation=90, ha="center", va="center", fontsize=69, fontweight="bold")
fig.text(0.030, ry[1], "OOD transfer", rotation=90, ha="center", va="center", fontsize=69, fontweight="bold")

legend_handles = [
    Patch(facecolor=GOLD, edgecolor=GOLD_EC, label="Gold"),
    Patch(facecolor=INSTR, edgecolor=INSTR_EC, label="Matched instruction"),
]
fig.legend(handles=legend_handles, loc="lower center", ncol=2, fontsize=75, frameon=False,
           bbox_to_anchor=(0.5, 0.005), handlelength=2.1, handleheight=1.5, handletextpad=0.6, columnspacing=3.0)

import os; os.makedirs("figures", exist_ok=True)
for ext in ("png", "pdf", "svg"):
    fig.savefig(f"figures/thesis_barplot_3col.{ext}", dpi=150, bbox_inches="tight", pad_inches=0.1, facecolor="white")
print("saved figures/thesis_barplot_3col.{png,pdf,svg}")
