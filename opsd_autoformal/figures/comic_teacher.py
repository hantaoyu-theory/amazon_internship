#!/usr/bin/env python3
"""A 3-panel comic: a teacher who already knows the answer gives a terrible, non-transferable
explanation of 300+14.  (Visual gag for the gold-privileged-distillation idea.)"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Ellipse, Rectangle, FancyArrow, Arc
plt.rcParams["font.family"] = "DejaVu Sans"

TEACH = "#4C6EF5"; STUD = "#F08C00"; SKIN = "#FFE0BD"; BOARD = "#2F5D50"; PANEL = "#FBF7EF"

def face(ax, cx, cy, r, mouth="smile"):
    ax.add_patch(Circle((cx, cy), r, fc=SKIN, ec="#333", lw=2, zorder=6))
    ax.add_patch(Circle((cx-0.35*r, cy+0.15*r), 0.09*r, fc="#333", zorder=7))
    ax.add_patch(Circle((cx+0.35*r, cy+0.15*r), 0.09*r, fc="#333", zorder=7))
    if mouth == "smile":
        ax.add_patch(Arc((cx, cy-0.15*r), 0.7*r, 0.6*r, theta1=200, theta2=340, lw=2, color="#333", zorder=7))
    elif mouth == "open":   # shocked "O"
        ax.add_patch(Ellipse((cx, cy-0.25*r), 0.35*r, 0.5*r, fc="#7a2b2b", ec="#333", lw=1.5, zorder=7))
    elif mouth == "talk":
        ax.add_patch(Ellipse((cx, cy-0.2*r), 0.5*r, 0.35*r, fc="#7a2b2b", ec="#333", lw=1.5, zorder=7))

def person(ax, cx, foot_y, s, color, mouth="smile", arm="down"):
    hr = 0.55*s
    hy = foot_y + 2.6*s
    # body (shirt triangle)
    ax.add_patch(Polygon([(cx, hy-hr), (cx-1.1*s, foot_y), (cx+1.1*s, foot_y)], closed=True,
                         fc=color, ec="#333", lw=2, zorder=5))
    face(ax, cx, hy, hr, mouth)
    # arm
    if arm == "point":
        ax.add_patch(Polygon([(cx+0.5*s, hy-1.2*hr), (cx+2.0*s, hy+0.2*hr), (cx+2.0*s, hy-0.1*hr),
                              (cx+0.6*s, hy-1.5*hr)], closed=True, fc=color, ec="#333", lw=1.5, zorder=6))
    elif arm == "up":
        ax.plot([cx-0.7*s, cx-1.4*s], [hy-1.3*hr, hy+0.6*hr], color="#333", lw=3, zorder=6)

def bubble(ax, x, y, w, h, text, tail, fs=15, fc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.35",
                                fc=fc, ec="#333", lw=2.2, zorder=8))
    tx, ty = tail
    ax.add_patch(Polygon([(x+w*0.35, y), (x+w*0.55, y), (tx, ty)], closed=True, fc=fc, ec="#333", lw=2.2, zorder=8))
    ax.add_patch(Polygon([(x+w*0.36, y+0.05), (x+w*0.54, y+0.05), (tx, ty)], closed=True, fc=fc, ec=fc, zorder=9))
    ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=fs, zorder=10, color="#222")

def thought(ax, x, y, w, h, text, toward, fs=12):
    ax.add_patch(Ellipse((x, y), w, h, fc="white", ec="#333", lw=2, zorder=8))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, style="italic", zorder=10, color="#555")
    for i, sc in enumerate([0.16, 0.10, 0.06]):
        ax.add_patch(Circle((x+(toward[0]-x)*(0.5+0.18*i), y+(toward[1]-y)*(0.5+0.18*i)),
                            sc*w, fc="white", ec="#333", lw=1.5, zorder=8))

def newpanel(ax, title):
    ax.set_xlim(0, 12); ax.set_ylim(0, 12); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Rectangle((0.15, 0.15), 11.7, 11.7, fc=PANEL, ec="#111", lw=3, zorder=0))
    ax.text(0.55, 11.3, title, fontsize=20, fontweight="bold", zorder=3, color="#111")

fig, axes = plt.subplots(1, 3, figsize=(21, 7.6))

# ---- Panel 1: the setup ----
ax = axes[0]; newpanel(ax, "1")
ax.add_patch(Rectangle((5.6, 6.7), 5.9, 3.9, fc=BOARD, ec="#5b3a1a", lw=5, zorder=1))
ax.text(8.55, 8.6, "300 + 14 = ?", color="white", fontsize=26, ha="center", va="center", zorder=2)
person(ax, 3.0, 1.2, 1.5, TEACH, mouth="talk", arm="point")
person(ax, 9.3, 1.2, 1.1, STUD, mouth="smile")
bubble(ax, 0.7, 7.2, 4.4, 2.2, "Alright! Let's\nsolve 300 + 14.", tail=(2.6, 6.0), fs=17)

# ---- Panel 2: the privileged teacher ----
ax = axes[1]; newpanel(ax, "2")
person(ax, 3.0, 1.2, 1.5, TEACH, mouth="talk", arm="up")
person(ax, 10.2, 1.2, 1.1, STUD, mouth="smile")
thought(ax, 2.4, 10.7, 2.3, 1.3, "(it's 314)", toward=(3.0, 9.2), fs=14)
bubble(ax, 3.6, 5.6, 7.7, 4.6,
       "Since the answer is 314,\nwe should probably draw\n100 circles and measure\ntheir circumferences...",
       tail=(3.7, 4.6), fs=17)

# ---- Panel 3: the student ----
ax = axes[2]; newpanel(ax, "3")
person(ax, 3.2, 1.2, 1.5, TEACH, mouth="talk", arm="up")
person(ax, 9.0, 1.2, 1.25, STUD, mouth="open", arm="up")
# the teacher has now brought a rope (to "measure the circumferences")
t = np.linspace(0, 1, 140)
rx = 1.15 + 0.5*np.sin(5.5*np.pi*t) - 0.05*t
ry = 5.55 - 3.5*t
ax.plot(rx, ry, color="#a9743f", lw=5, solid_capstyle="round", zorder=4)
ax.add_patch(Ellipse((1.15, 1.75), 1.7, 0.9, angle=12, fill=False, ec="#a9743f", lw=5, zorder=4))
# sweat drop on the student
ax.add_patch(Polygon([(10.05, 8.7), (10.32, 8.3), (9.78, 8.3)], closed=True, fc="#7FB3FF", ec="#3b6fb6", lw=1, zorder=8))
bubble(ax, 6.3, 8.2, 4.3, 3.0, "What?!", tail=(8.6, 7.6), fs=34, fc="#FFF3BF")
bubble(ax, 0.5, 8.4, 5.0, 2.5, "So go ahead and\nmeasure their\ncircumferences!", tail=(2.6, 7.2), fs=15)

fig.tight_layout()
import os; os.makedirs("figures", exist_ok=True)
fig.savefig("figures/comic_teacher.png", dpi=150, bbox_inches="tight", facecolor="white")
print("saved figures/comic_teacher.png")
