#!/usr/bin/env python3
"""OPCD-in-autoformalization figure. Three images side by side (no A/B/C letters), vertical dividers.
Within each image, rightward flow, two rows:
  TOP    teacher + light-blue input box  --arrow-->  light-red/green box (reasoning, "…", final FOL)
  BOTTOM student (below teacher) + light-blue box (premises only)
Input box: image 1 premises only; images 2-3 stack X (faint-blue premises) over Y (light-gold privilege).
Output red (wrong FOL) for image 1, green (correct) for 2-3; all output text black. Cartoons are vectors."""
import matplotlib, math
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Ellipse, Polygon, Rectangle, Wedge, Arc

plt.rcParams["font.family"] = "STIXGeneral"; plt.rcParams["mathtext.fontset"] = "stix"
FSB = 24
DY, PADV, PADH, ROUND = 1.50, 0.85, 1.15, 0.22     # bigger text + roomier boxes
GREEN, RED = "#15803D", "#D64545"
INPUT_BG  = "#F0F6FF"   # light blue (lighter outer, so the premises box reads against it)
DARKBLUE  = "#DBEAFE"   # X premises box + student box — the autoformalization figure's blue
GOLD_BG   = "#FEF7DA"   # Y: privilege (lighter gold)
FOL_OK_BG = "#DCFCE7"; FOL_BAD_BG = "#FEE2E2"; SKIN = "#F3C9A0"   # green/red = autoformalization figure

fig, ax = plt.subplots(figsize=(36.7, 15.3)); ax.set_xlim(0, 120); ax.set_ylim(0, 50); ax.axis("off")  # A/B/C stacked, ONE row each; autocrop trims
fig.canvas.draw(); R = fig.canvas.get_renderer(); INV = ax.transData.inverted()
def tw(s, fs=FSB):
    t = ax.text(0, 0, s, fontsize=fs); w = t.get_window_extent(R).width; t.remove()
    return INV.transform((w, 0))[0] - INV.transform((0, 0))[0]
def maxw(lines): return max(tw(c)+ind for c, ind in lines)
def rbox(x0, yc, w, h, fc, ec="none", lw=0):
    ax.add_patch(FancyBboxPatch((x0, yc-h/2), w, h, boxstyle=f"round,pad=0.02,rounding_size={ROUND}",
        lw=lw, edgecolor=ec, facecolor=fc, zorder=2))
def put(xleft, yc, lines, tc="black"):
    ytop = yc + (len(lines)-1)*DY/2
    for i, (c, ind) in enumerate(lines):
        ax.text(xleft+ind, ytop-i*DY, c, ha="left", va="center", fontsize=FSB, color=tc, zorder=4)
def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=22, lw=2.4, color="black", zorder=3))
def carrow(x0, y0, x1, y1, rad):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>", mutation_scale=30, lw=3.2, color="black", zorder=3))

PREM = [("Premises:",0.0),("1. Every philosopher is mortal.",0.45),("2. Socrates is a philosopher.",0.45),
        ("Statement: Socrates is mortal.",0.0),("Translate the premises and statement into FOL.",0.0)]
GOLD  = [("∀x (philosopher(x) → mortal(x))",0.0),("philosopher(socrates)",0.0)]
INSTR = [("Do not drop ∀ :",0.0),("“Every A is B”  ⇒  ∀x (A(x) → B(x))",0.0)]
FOL_BAD = [("philosopher(x) → mortal(x)",0.0),("philosopher(socrates)",0.0),("⊢ mortal(socrates)",0.0)]
FOL_OK  = [("∀x (philosopher(x) → mortal(x))",0.0),("philosopher(socrates)",0.0),("⊢ mortal(socrates)",0.0)]
# reasoning (black), then a standalone "…" line, then the produced FOL
REAS = {0:["Okay, I need to translate the","premises and statement into FOL."],
        1:["Okay, here is the gold FOL for","these statements and question."],
        2:["Okay, I must make sure no ∀ is","dropped in the translation."]}

def bh(lines): return (len(lines)-1)*DY + 2*PADV
W_PREM = maxw(PREM) + 2*PADH; H_PREM = bh(PREM)
INP, GAPv = 0.55, 0.7
def input_box(x0, yc, ylines, bg=INPUT_BG):                    # returns (right_edge, height)
    if ylines is None:                                         # premises-only (teacher img1 / student)
        rbox(x0, yc, W_PREM, H_PREM, bg); put(x0+PADH, yc, PREM); return x0+W_PREM, H_PREM
    hX, hY = H_PREM, bh(ylines)
    W = W_PREM + 2*INP; H = hX + GAPv + hY + 2*INP
    rbox(x0, yc, W, H, INPUT_BG)
    yX = yc + H/2 - INP - hX/2; rbox(x0+INP, yX, W_PREM, hX, DARKBLUE); put(x0+INP+PADH, yX, PREM)
    yY = yc - H/2 + INP + hY/2; rbox(x0+INP, yY, W_PREM, hY, GOLD_BG); put(x0+INP+PADH, yY, ylines)
    return x0+W, H

def output_box(x0, yc, reas, fol, bg):
    lines = list(reas) + ["…"] + [c for c, _ in fol]           # all black; "…" centred
    w = max(tw(s) for s in lines) + 2*PADH; h = (len(lines)-1)*DY + 2*PADV
    rbox(x0, yc, w, h, bg)
    ytop = yc + (len(lines)-1)*DY/2
    for i, s in enumerate(lines):
        if s == "…": ax.text(x0+w/2, ytop-i*DY, s, ha="center", va="center", fontsize=FSB, color="black", zorder=4)
        else:        ax.text(x0+PADH, ytop-i*DY, s, ha="left", va="center", fontsize=FSB, color="black", zorder=4)
    return x0+w
WOUT = max(max(tw(t) for t in REAS[k]) for k in REAS)
WOUT = max(WOUT, maxw(FOL_OK), maxw(FOL_BAD)) + 2*PADH
H_OUT = 5*DY + 2*PADV                                          # height of the 6-line teacher output boxes

OUTL = "#374151"                                    # soft dark outline
def _bust(cx, cy, s, shirt, hrf=1.0):
    hr, hy = 0.52*s*hrf, 0.80*s
    tw_, th_ = 2.05*s, 1.7*s
    ax.add_patch(FancyBboxPatch((cx-tw_/2, cy-1.45*s), tw_, th_,
        boxstyle=f"round,pad=0,rounding_size={0.6*s}", mutation_aspect=1, fc=shirt, ec=OUTL, lw=2.0, zorder=4))
    ax.add_patch(Rectangle((cx-0.18*s, cy+hy-hr-0.02*s), 0.36*s, 0.34*s, fc=SKIN, ec=OUTL, lw=1.4, zorder=4))  # neck
    for dx in (-1, 1): ax.add_patch(Circle((cx+dx*hr, cy+hy), 0.11*s, fc=SKIN, ec=OUTL, lw=1.4, zorder=4))     # ears
    ax.add_patch(Circle((cx, cy+hy), hr, fc=SKIN, ec=OUTL, lw=2.0, zorder=5))                                  # head
    return hr, cy+hy

def draw_student(cx, cy, s=1.0):                     # cheerful kid, template-style big eyes, light-grey top
    hr, cyh = _bust(cx, cy, s, "#D2D6DC", hrf=1.22)
    hair = "#7A4A22"
    ax.add_patch(Wedge((cx, cyh+0.04*s), hr+0.04*s, 15, 165, width=0.42*s, fc=hair, ec="none", zorder=6))  # hair cap
    ax.add_patch(Circle((cx+0.02*s, cyh+hr*0.98), 0.14*s, fc=hair, ec="none", zorder=6))                   # cowlick
    ly, ex = cyh+0.05*s, 0.25*s                                                                            # big expressive eyes
    for dx in (-ex, ex):
        ax.add_patch(Ellipse((cx+dx, ly), 0.30*s, 0.38*s, fc="white", ec=OUTL, lw=1.8, zorder=7))          # eye white
        ax.add_patch(Circle((cx+dx, ly-0.02*s), 0.14*s, fc="#5A2A18", ec="none", zorder=8))                # iris
        ax.add_patch(Circle((cx+dx, ly-0.03*s), 0.065*s, fc="#1c0d07", ec="none", zorder=8))               # pupil
        ax.add_patch(Circle((cx+dx-0.055*s, ly+0.05*s), 0.052*s, fc="white", ec="none", zorder=9))         # catch-light
        ax.add_patch(Circle((cx+dx+0.05*s, ly-0.06*s), 0.022*s, fc="white", ec="none", zorder=9))          # small glint
    for dx in (-ex, ex):
        ax.add_patch(Arc((cx+dx, ly+0.27*s), 0.30*s, 0.20*s, theta1=25, theta2=155, lw=3.2, color="#5A3A22", zorder=8))  # brows
    for dx in (-0.36, 0.36):
        ax.add_patch(Circle((cx+dx*s, cyh-0.30*s), 0.085*s, fc="#F7B6C2", ec="none", zorder=6))            # rosy cheeks
    ax.add_patch(Arc((cx, cyh-0.28*s), 0.34*s, 0.30*s, theta1=205, theta2=335, lw=2.4, color="#8a4b22", zorder=8))  # smile

def draw_teacher(cx, cy, s=1.0):                     # Einstein (wild grey hair + bushy moustache)
    hr, cyh = _bust(cx, cy, s, "#5B6472")
    ax.add_patch(Polygon([[cx-0.22*s, cy+0.30*s],[cx, cy-0.16*s],[cx+0.22*s, cy+0.30*s]], closed=True,
                 fc="white", ec=OUTL, lw=1.4, zorder=5))                                                   # collar
    hair, hedge = "#ECEDEF", "#AEB4BD"
    for dx, dy, r in [(-0.92,0.10,0.42),(-0.72,0.55,0.46),(-0.34,0.88,0.44),(0.02,0.98,0.44),
                      (0.38,0.88,0.44),(0.74,0.55,0.46),(0.92,0.10,0.42),(-0.55,-0.18,0.34),(0.55,-0.18,0.34)]:
        ax.add_patch(Circle((cx+dx*s, cyh+dy*s), r*s, fc=hair, ec=hedge, lw=1.3, zorder=4))                # wild hair (behind head)
    ax.add_patch(Circle((cx, cyh), hr, fc=SKIN, ec=OUTL, lw=2.0, zorder=5))                                # head over hair
    for dx in (-0.20, 0.20): ax.add_patch(Ellipse((cx+dx*s, cyh+0.25*s), 0.22*s, 0.10*s, fc=hedge, ec="none", zorder=8))  # bushy brows
    for dx in (-0.20, 0.20): ax.add_patch(Circle((cx+dx*s, cyh+0.09*s), 0.05*s, fc="#1f2937", zorder=8))   # eyes
    ax.add_patch(Ellipse((cx, cyh-0.24*s), 0.54*s, 0.20*s, fc=hair, ec=hedge, lw=1.3, zorder=8))           # bushy moustache
    ax.add_patch(Arc((cx, cyh-0.40*s), 0.26*s, 0.16*s, theta1=210, theta2=330, lw=1.6, color="#8a4b22", zorder=7))       # small smile

S = 0.95; ROW_MID = 6.35; w_white = 8.0
# one row per image, left->right: student input -> white rollout <-score- teacher(+input) -> teacher output
BAND = 4.0 + W_PREM + 4.0 + w_white + 6.5 + 2.8 + (W_PREM + 2*INP) + 4.0 + WOUT + 1.0

def draw_image(xo, yo, ylines, fol, reas, bg):
    yc = yo + ROW_MID
    draw_student(xo+2.0, yc, S)                                   # student, left of its input box
    xsr, _ = input_box(xo+4.0, yc, None, bg=DARKBLUE)            # student input box (premises)
    wl = xo + 4.0 + W_PREM + 4.0                                  # white rollout box
    arrow(xsr+0.4, yc, wl-0.4, yc)                                # student produces its rollout
    rbox(wl, yc, w_white, 2.8, "white", ec="#111827", lw=1.8)
    ax.text(wl+w_white/2, yc, "…", ha="center", va="center", fontsize=FSB, color="black", zorder=4)
    wr = wl + w_white
    xtc = wr + 6.5                                                # teacher cartoon
    draw_teacher(xtc, yc, S)
    arrow(xtc-2.2, yc, wr+0.4, yc)                                # score arrow: teacher -> rollout (points LEFT)
    ax.text((xtc-2.2 + wr+0.4)/2, yc+1.9, "score", ha="center", va="center",
            fontsize=FSB+2, fontweight="bold", fontstyle="italic", color="#334155", zorder=5)
    xtr, _ = input_box(xtc+2.8, yc, ylines, bg=DARKBLUE)          # teacher input box
    ol = xtr + 4.0
    arrow(xtr+0.4, yc, ol-0.4, yc)                                # teacher produces reasoning + FOL
    output_box(ol, yc, reas, fol, bg)

# Vertical stack A (top) / B / C (bottom), ONE row each. The rows have different content heights
# (no-privilege's teacher box is premises-only, hence shorter), so we place them with UNIFORM GAPS
# instead of a fixed pitch: every title->own-boxes gap = GAP_TB, and every boxes->next-title-below
# gap = GAP_BT. This keeps the whitespace above and below each title identical across all three rows.
TX = BAND/2
GAP_TB, GAP_BT = 1.6, 2.7
H_STACK = H_PREM + GAPv + bh(GOLD) + 2*INP          # teacher input box height when a privilege box is stacked (gold/instr)
half_stack = max(H_STACK, H_OUT)/2                  # tallest-box half-height for the gold / instruction rows
half_prem  = max(H_PREM,  H_OUT)/2                  # ... for the no-privilege row (premises-only teacher box; output box is tallest)
yc_C = ROW_MID                                                        # instruction (bottom) anchors the stack
yc_B = yc_C + half_stack + half_stack + GAP_TB + GAP_BT               # gold above it
yc_A = yc_B + half_prem  + half_stack + GAP_TB + GAP_BT               # no-privilege at the top
draw_image(0.0, yc_C-ROW_MID, INSTR, FOL_OK,  REAS[2], FOL_OK_BG)              # C (bottom)
draw_image(0.0, yc_B-ROW_MID, GOLD,  FOL_OK,  REAS[1], FOL_OK_BG)              # B (middle)
draw_image(0.0, yc_A-ROW_MID, None,  FOL_BAD, REAS[0], FOL_BAD_BG)             # A (top)
for yc, half, lab in [(yc_A, half_prem,  "No privilege"),
                      (yc_B, half_stack, "Gold FOL privilege"),
                      (yc_C, half_stack, "Instruction privilege")]:
    ax.text(TX, yc+half+GAP_TB, lab, ha="center", va="center",
            fontsize=FSB+9, fontweight="bold", color="#1f2937", zorder=6)

import os; os.makedirs("figures", exist_ok=True)
from matplotlib.transforms import Bbox
fig.canvas.draw(); R = fig.canvas.get_renderer()
_keep = ("FancyBboxPatch","FancyArrowPatch","Text","Circle","Polygon","Rectangle","Wedge","Arc","Line2D","PathPatch")
_ext = [a.get_window_extent(R) for a in ax.get_children() if a.__class__.__name__ in _keep and a is not ax.patch]
_ext = [b for b in _ext if b.width > 0 or b.height > 0]
_u = Bbox.union(_ext); _pad = 6
_u = Bbox.from_extents(_u.x0-_pad, _u.y0-_pad, _u.x1+_pad, _u.y1+_pad)
_bb_in = _u.transformed(fig.dpi_scale_trans.inverted())
for ext in ("png","svg","pdf"):
    fig.savefig(f"figures/opcd_autoformal.{ext}", dpi=200, bbox_inches=_bb_in, facecolor="white")
print("saved figures/opcd_autoformal.{png,svg,pdf}")
