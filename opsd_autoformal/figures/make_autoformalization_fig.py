#!/usr/bin/env python3
"""Autoformalization figure. Input = a lighter-blue borderless panel holding TWO equal side-by-side
boxes: a DARK-BLUE premises/statement box (white text, left) and a GOLD Gold-FOL-privilege box (right).
The two FOL boxes are borderless light-red. Qwen logo off the arrows; italic Vampire; True/Unknown
verdicts with tick/cross; green outer parens show what the wrong branch drops. All corners well rounded."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image
import numpy as np

plt.rcParams["font.family"] = "STIXGeneral"; plt.rcParams["mathtext.fontset"] = "stix"
_LOGO_IMG = Image.open("figures/qwen.png").convert("RGBA")
_bb = _LOGO_IMG.getbbox()
if _bb: _LOGO_IMG = _LOGO_IMG.crop(_bb)
_LOGO_ZOOM = 0.115 * 426 / _LOGO_IMG.width * 0.85
FS, FS_TRUE, FS_VAMP = 17, 22, 16
DY, PADV, PADH = 0.40, 0.32, 0.32
ROUND = 0.20                              # smoother corners on every box
GREEN, RED = "#15803D", "#D64545"
INPUT_BG = "#DBEAFE"      # lighter blue: the input panel
PREM_BG  = "#BFDBFE"      # light blue, only slightly darker than the panel: premises box
GOLD_BG  = "#FEF3C7"      # lighter gold: privilege box
FOL_OK_BG  = "#DCFCE7"    # light green: correct (upper) FOL box
FOL_BAD_BG = "#FEE2E2"    # light red: wrong (lower) FOL box

fig, ax = plt.subplots(figsize=(26, 5.8)); ax.set_xlim(0, 40); ax.set_ylim(0, 6.2); ax.axis("off")
fig.canvas.draw(); R = fig.canvas.get_renderer(); INV = ax.transData.inverted()
def tw(s, fs=FS):
    t = ax.text(0, 0, s, fontsize=fs); w = t.get_window_extent(R).width; t.remove()
    return INV.transform((w, 0))[0] - INV.transform((0, 0))[0]
def lw(c): return tw(c) if isinstance(c, str) else sum(tw(t) for t, _ in c)

def box(x0, yc, lines, w=None, fc="white", ec="black", lw_=2.0, tc="black", nrows=None):
    if w is None: w = max(ind+lw(c) for c, ind in lines) + 2*PADH
    n = nrows or len(lines); h = (n-1)*DY + 2*PADV
    ax.add_patch(FancyBboxPatch((x0, yc-h/2), w, h, boxstyle=f"round,pad=0.02,rounding_size={ROUND}",
        lw=lw_, edgecolor=ec, facecolor=fc, zorder=2))
    ytop = yc + (len(lines)-1)*DY/2
    for i, (c, ind) in enumerate(lines):
        x = x0+PADH+ind; y = ytop-i*DY
        if isinstance(c, str):
            ax.text(x, y, c, ha="left", va="center", fontsize=FS, color=tc, zorder=3)
        else:
            for txt, col in c:
                ax.text(x, y, txt, ha="left", va="center", fontsize=FS, color=col, zorder=3); x += tw(txt)
    return x0+w, h

def input_panel(x0, yc):
    prem = [("Premises:", 0.0), ("1. Every philosopher is mortal.", 0.45),
            ("2. Socrates is a philosopher.", 0.45), ("Statement: Socrates is mortal.", 0.0),
            ("Translate the premises and statement into FOL.", 0.0)]
    r, _ = box(x0, yc, prem, fc=INPUT_BG, ec="none", lw_=0, tc="black")   # single light-blue box, premises only
    return r

def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=26, lw=2.8, color="black", zorder=3))

def logo_on(x0, y0, x1, y1, side, zoom=_LOGO_ZOOM, off=54):
    p0 = ax.transData.transform((x0, y0)); p1 = ax.transData.transform((x1, y1))
    d = (p1 - p0) / np.hypot(*(p1 - p0)); perp = np.array([-d[1], d[0]])
    cx, cy = INV.transform((p0 + p1) / 2 + side * off * perp)
    ang = np.degrees(np.arctan2(d[1], d[0]))
    im = _LOGO_IMG.rotate(ang, expand=True, resample=Image.BICUBIC, fillcolor=(0, 0, 0, 0))
    _b = im.getbbox()
    if _b: im = im.crop(_b)
    ax.add_artist(AnnotationBbox(OffsetImage(np.asarray(im), zoom=zoom), (cx, cy), frameon=False, zorder=6))

def tick(cx, cy, s, col):
    ax.plot([cx-0.55*s, cx-0.12*s, cx+0.65*s], [cy-0.05*s, cy-0.5*s, cy+0.55*s],
            color=col, lw=4.0, solid_capstyle="round", solid_joinstyle="round", zorder=8, clip_on=False)
def cross(cx, cy, s, col):
    for a, b in (((-.5, -.5), (.5, .5)), ((-.5, .5), (.5, -.5))):
        ax.plot([cx+a[0]*s, cx+b[0]*s], [cy+a[1]*s, cy+b[1]*s], color=col, lw=4.0,
                solid_capstyle="round", zorder=8, clip_on=False)

def verdict(x0, yc, word, ok, W):
    h = 1.35
    ax.add_patch(FancyBboxPatch((x0, yc-h/2), W, h, boxstyle=f"round,pad=0.02,rounding_size={ROUND}",
        lw=2.0, edgecolor="black", facecolor="white", zorder=2))
    ww = tw(word, FS_TRUE); gap = 0.34; mres = 0.72; cont = ww + gap + mres
    sx = x0 + (W - cont)/2
    ax.text(sx, yc, word, ha="left", va="center", fontsize=FS_TRUE, fontweight="bold", color="black")
    (tick if ok else cross)(sx + ww + gap + mres/2, yc, 0.48, GREEN if ok else RED)

# ---- rows ----
y_mid, y_top, y_bot = 2.95, 3.95, 1.95
FOL_ok = [("∀x (philosopher(x) → mortal(x))", 0.0),
          ("philosopher(socrates)", 0.0), ("⊢ mortal(socrates)", 0.0)]
FOL_bad = [("philosopher(x) → mortal(x)", 0.0), ("philosopher(socrates)", 0.0), ("⊢ mortal(socrates)", 0.0)]

nl_r = input_panel(0.5, y_mid)
fol_x = nl_r + 2.7
wFOL = max(max(i+lw(c) for c, i in FOL_ok), max(i+lw(c) for c, i in FOL_bad)) + 2*PADH
fol_r, _ = box(fol_x, y_top, FOL_ok, w=wFOL, fc=FOL_OK_BG, ec="none", lw_=0)
box(fol_x, y_bot, FOL_bad, w=wFOL, fc=FOL_BAD_BG, ec="none", lw_=0)

tA = (nl_r+0.15, y_mid+0.55, fol_x-0.12, y_top)
bA = (nl_r+0.15, y_mid-0.55, fol_x-0.12, y_bot)
arrow(*tA); arrow(*bA)
logo_on(*tA, +1); logo_on(*bA, -1)

ver_x = fol_r + 2.7
wVER = tw("Unknown", FS_TRUE) + 0.34 + 0.72 + 2*0.40
for y in (y_top, y_bot):
    arrow(fol_r+0.15, y, ver_x-0.15, y)
    ax.text((fol_r+ver_x)/2, y+0.24, "Vampire", ha="center", va="bottom", fontsize=FS_VAMP, fontstyle="italic")
verdict(ver_x, y_top, "True", True, wVER)
verdict(ver_x, y_bot, "Unknown", False, wVER)

import os; os.makedirs("figures", exist_ok=True)
from matplotlib.transforms import Bbox
fig.canvas.draw(); R = fig.canvas.get_renderer()
_keep = ("FancyBboxPatch", "FancyArrowPatch", "Text", "AnnotationBbox", "Line2D")
_ext = [a.get_window_extent(R) for a in ax.get_children() if a.__class__.__name__ in _keep]
_ext = [b for b in _ext if b.width > 0 or b.height > 0]
_u = Bbox.union(_ext); _pad = 3
_u = Bbox.from_extents(_u.x0-_pad, _u.y0-_pad, _u.x1+_pad, _u.y1+_pad)
_bb_in = _u.transformed(fig.dpi_scale_trans.inverted())
for ext in ("png", "svg", "pdf"):
    fig.savefig(f"figures/autoformalization_pipeline.{ext}", dpi=300, bbox_inches=_bb_in, facecolor="white")
print("saved")
