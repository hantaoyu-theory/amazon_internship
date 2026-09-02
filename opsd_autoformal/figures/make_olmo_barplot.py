#!/usr/bin/env python3
"""OLMo-3 cross-family bar plot (same style as thesis_barplot): Base vs Gold vs matched instruction,
ABSOLUTE pass^4 (OPCD, 7B-Think student <- 32B-Think teacher). Four sections, one group of 3 bars each:
  ProofWriter (in-dom) | ProofWriter->ProverQA (OOD) | ProverQA (in-dom) | ProverQA->ProofWriter (OOD).
Matched instruction = forall-drop for ProofWriter-trained sections, Coref for ProverQA-trained sections."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams["font.family"] = "STIXGeneral"; plt.rcParams["mathtext.fontset"] = "stix"

BASE, GOLD, INSTR = "#B4B9BF", "#E0A82E", "#3B6FB6"
# (header, base, gold, matched-instruction pass^4)
SECTIONS = [
 ("ProofWriter",                  54.4, 81.2, 83.6),   # ProofWriter-native, in-domain; instr=forall-drop
 ("ProofWriter $\\to$ ProverQA",  43.4, 33.4, 49.8),   # OOD; instr=forall-drop
 ("ProverQA",                     43.5, 49.3, 53.2),   # ProverQA-native, in-domain; instr=Coref
 ("ProverQA $\\to$ ProofWriter",  67.7, 59.0, 75.6),   # OOD; instr=Coref
]
LEG = ["Base", "Gold", "Matched instruction"]
BW = 0.62; OFF = 0.70; GAP = 3.3

fig, ax = plt.subplots(figsize=(19, 9.2))
centers = [g*GAP for g in range(len(SECTIONS))]
for s,(hdr,b,gd,ins) in enumerate(SECTIONS):
    x = centers[s]
    for off,val,col,ec,lab in [(-OFF,b,BASE,"#6b6f75","Base"),(0,gd,GOLD,"#7a5a10","Gold"),
                                (OFF,ins,INSTR,"#1e3f6b","Matched instruction")]:
        r = ax.bar(x+off, val, BW, color=col, edgecolor=ec, linewidth=0.9,
                   label=(lab if s==0 else None))[0]
        ax.annotate(f"{val:.1f}", (r.get_x()+r.get_width()/2, val), ha="center", va="bottom",
                    xytext=(0,3), textcoords="offset points", fontsize=26, color="#222")

# section headlines ABOVE each group (like thesis_barplot); no per-bar x-ticks (single config)
for s,(hdr,_,_,_) in enumerate(SECTIONS):
    ax.text(centers[s], 1.02, hdr, transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=30, fontweight="bold")
ax.set_xticks([])
ax.set_xlabel("Olmo3-7B-Thinking student and Olmo3-32B-Thinking teacher", fontsize=32, labelpad=16)
ax.set_ylabel("pass$^4$", fontsize=34)
ax.set_ylim(0, 98); ax.set_yticks([0,20,40,60,80,100])
ax.legend(fontsize=27, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.93),
          handlelength=1.3, borderaxespad=0.4)   # over the short middle groups, below the headlines
ax.spines[["top","right"]].set_visible(False)
ax.tick_params(axis="y", labelsize=28); ax.tick_params(axis="x", labelsize=25)
fig.tight_layout()
import os; os.makedirs("figures", exist_ok=True)
for ext in ("png","pdf","svg"):
    fig.savefig(f"figures/olmo_barplot.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
print("saved figures/olmo_barplot.{png,pdf,svg}")
