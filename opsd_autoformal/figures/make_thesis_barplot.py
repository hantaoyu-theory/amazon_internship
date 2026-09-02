#!/usr/bin/env python3
"""Main results figure -- 2x2, VAMPIRE pass^4 (+/-1 SE bootstrap). z3 not used.
Columns: Qwen3-4B->1.7B | Olmo3-32B->7B.   Rows: in-domain / OOD transfer.
Bars: Gold (grey) and the instruction matched to the TRAINING dataset (blue). On the OOD panels a 3rd
GREEN bar = the instruction matched to the OOD TARGET dataset (Coref->ProverQA, forall-drop->ProofWriter,
Unparse->ProntoQA). Yellow dashed line = no-privilege base; number above each bar = delta pass^4 vs base.
Values: results/errorbars/_summary.json (base/gold/source-instr) + green_summary.json (target-instr)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, json
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
plt.rcParams["font.family"] = "STIXGeneral"; plt.rcParams["mathtext.fontset"] = "stix"

GREY, GREY_EC = "#8A8D91", "#5f6368"
BLUE, BLUE_EC = "#5C93D6", "#2f5d94"
GREEN, GREEN_EC = "#2F9E44", "#1b5e2a"
BASE_LC = "#F5B800"
MATCHED = {"ProverQA": "coref", "ProofWriter": "fadrop", "ProntoQA": "unpars"}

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
G = json.load(open("results/errorbars/green_summary.json"))
GIDX = {(g["teacher"], g["train_ds"], g["target"]): g for g in G}
def sm(t, tr, tg, p): e = IDX[(t, tr, tg, p)]; return e["mean"], e["se"]
def gm(t, tr, tg): g = GIDX[(t, tr, tg)]; return g["mean_pass4"], g["se"]

QIN = ["ProverQA", "ProofWriter", "ProntoQA"]; OIN = ["ProverQA", "ProofWriter"]
QOOD = [("ProverQA", "ProofWriter"), ("ProofWriter", "ProverQA"), ("ProntoQA", "ProverQA")]
OOOD = [("ProofWriter", "ProverQA"), ("ProverQA", "ProofWriter")]

EKW = dict(ecolor="#111", elinewidth=3.8, capsize=15, capthick=3.8)
FS_NUM = 52; FS_TICK = 50.4
def num(ax, x, m, s, b):
    ax.annotate(f"{m-b:+.1f}", (x, max(m + s, b)), ha="center", va="bottom", xytext=(0, 6),
                textcoords="offset points", fontsize=FS_NUM, color="#222", zorder=9)

def twobar(ax, t, pairs, rot=False):   # gold + train-dataset instruction (in-domain panels, and OLMo OOD w/o green)
    x = np.arange(len(pairs)); W = 0.34; O = 0.19; NO = 0.24
    tops = []; labels = []
    for i, (tr, tg) in enumerate(pairs):
        b = sm(t, tr, tg, "base")[0]; g = sm(t, tr, tg, "gold"); ins = sm(t, tr, tg, MATCHED[tr])
        ax.bar(i - O, g[0], W, color=GREY, edgecolor=GREY_EC, lw=0.9, yerr=g[1], error_kw=EKW, zorder=2)
        ax.bar(i + O, ins[0], W, color=BLUE, edgecolor=BLUE_EC, lw=0.9, yerr=ins[1], error_kw=EKW, zorder=2)
        ax.hlines(b, i - 0.42, i + 0.42, color=BASE_LC, linestyle=(0, (4, 2.5)), linewidth=6.5, zorder=6)
        num(ax, i - O, g[0], g[1], b); num(ax, i + O, ins[0], ins[1], b)   # numbers centered over their bars
        tops += [g[0] + g[1], ins[0] + ins[1], b]
        labels.append(tr if tr == tg else f"{tr}$\\to${tg}")
    _finish(ax, x, labels, max(tops), rot, anchor=(O + W / 2) if rot else 0.0)

def threebar(ax, t, pairs, rot=False):   # gold + source (train) instr + green target (eval) instr  (Qwen OOD)
    x = np.arange(len(pairs)); W = 0.24; O = 0.29; NO = 0.30
    tops = []; labels = []
    for i, (tr, tg) in enumerate(pairs):
        b = sm(t, tr, tg, "base")[0]; g = sm(t, tr, tg, "gold"); src = sm(t, tr, tg, MATCHED[tr]); tgt = gm(t, tr, tg)
        ax.bar(i - O, g[0], W, color=GREY, edgecolor=GREY_EC, lw=0.9, yerr=g[1], error_kw=EKW, zorder=2)
        ax.bar(i, src[0], W, color=BLUE, edgecolor=BLUE_EC, lw=0.9, yerr=src[1], error_kw=EKW, zorder=2)
        ax.bar(i + O, tgt[0], W, color=GREEN, edgecolor=GREEN_EC, lw=0.9, yerr=tgt[1], error_kw=EKW, zorder=2)
        ax.hlines(b, i - 0.45, i + 0.45, color=BASE_LC, linestyle=(0, (4, 2.5)), linewidth=6.5, zorder=6)
        num(ax, i - NO, g[0], g[1], b); num(ax, i, src[0], src[1], b); num(ax, i + NO, tgt[0], tgt[1], b)
        tops += [g[0] + g[1], src[0] + src[1], tgt[0] + tgt[1], b]
        labels.append(f"{tr}$\\to${tg}")
    _finish(ax, x, labels, max(tops), rot, anchor=(O + W / 2) if rot else 0.0)

def _finish(ax, x, labels, ymax, rot, anchor=0.0):
    if rot:
        ax.set_xticks(x + anchor)
        ax.set_xticklabels(labels, fontsize=FS_TICK, rotation=10, ha="right", rotation_mode="anchor")
    else:
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=FS_TICK)
    ax.set_ylim(0, ymax * 1.45)
    ax.tick_params(axis="x", length=0, pad=12); ax.tick_params(axis="y", labelsize=33)
    ax.spines[["top", "right"]].set_visible(False); ax.set_ylabel("pass$^4$", fontsize=39)

fig, axes = plt.subplots(2, 2, figsize=(46, 12))
twobar(axes[0][0], "4b", [(d, d) for d in QIN]); twobar(axes[0][1], "32b", [(d, d) for d in OIN])
twobar(axes[1][0], "4b", QOOD, rot=True); twobar(axes[1][1], "32b", OOOD, rot=False)

legend_handles = [
    Line2D([0], [0], color=BASE_LC, linestyle=(0, (4, 2.5)), linewidth=6.5, label="Base (no privilege)"),
    Patch(facecolor=GREY, edgecolor=GREY_EC, label="Gold"),
    Patch(facecolor=BLUE, edgecolor=BLUE_EC, label="Matched instruction"),
]
fig.legend(handles=legend_handles, loc="lower center", ncol=3, fontsize=52, frameon=False, bbox_to_anchor=(0.5, 0.01))
fig.tight_layout(rect=[0.06, 0.14, 1, 0.82], h_pad=5.0)

cx = [(axes[0][j].get_position().x0 + axes[0][j].get_position().x1) / 2 for j in range(2)]
fig.text(0.055, 0.955, "Teacher", ha="left", va="center", fontsize=58, fontweight="bold")
fig.text(0.055, 0.875, "Student", ha="left", va="center", fontsize=58, fontweight="bold")
for j, t in enumerate(["Qwen3-4B", "Olmo3-32B"]):
    fig.text(cx[j], 0.955, t, ha="center", va="center", fontsize=58)
for j, s in enumerate(["Qwen3-1.7B", "Olmo3-7B"]):
    fig.text(cx[j], 0.875, s, ha="center", va="center", fontsize=58)
ry = [(axes[i][0].get_position().y0 + axes[i][0].get_position().y1) / 2 for i in range(2)]
fig.text(0.012, ry[0], "In-domain", rotation=90, ha="center", va="center", fontsize=42, fontweight="bold")
fig.text(0.012, ry[1], "OOD transfer", rotation=90, ha="center", va="center", fontsize=42, fontweight="bold")

import os; os.makedirs("figures", exist_ok=True)
for ext in ("png", "pdf", "svg"):
    fig.savefig(f"figures/thesis_barplot.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.02, facecolor="white")
print("saved figures/thesis_barplot.{png,pdf,svg}")
