#!/usr/bin/env python3
"""Regenerate Table 6 (Olmo3-32B->7B in-domain + OOD pass^4/avg@8 improvement over base OPCD)
from committed error-bar JSONs in results/errorbars/. Fully reproducible: every cell used here
is a committed file. ProverQA/ProofWriter targets = open-world (ow); ProntoQA target = closed-world
(cwa). Deltas are over the no-privilege base of the SAME trained-on set, using each cell's own
in-domain peak checkpoint (the only step for which all three eval targets were rolled out; base
peaks at step 50). Emits docs/table6_regen.tex and prints the table.
Run: python3 build_table6_olmo.py"""
import json, os
E = "results/errorbars"
def load(cell, tgt):
    d = json.load(open(f"{E}/{cell}__{tgt}.json"))
    return round(d["avg8"], 2), round(d["mean_pass4"], 2)
def dl(p, b): return round(round(p, 1) - round(b, 1), 1)

SETS = [
    ("ProverQA", "pqtrained_olmo3_7b_seeing_32b_{}",
     [("+Gold", "gold_opd"), ("+Coref", "base_coref_opd")]),
    ("ProofWriter", "pwtrained_olmo3_7b_seeing_32b_{}",
     [("+Gold", "gold_opd"), (r"+$\forall$-drop", "base_fadrop_opd")]),
]
TARGETS = ["ProverQA", "ProofWriter", "ProntoQA"]

def fmt(d): return f"{d:+.1f}"
rows = []
print(f"{'Trained':11} {'Priv':12} | " + "  ".join(f"{t[:4]:>13}" for t in TARGETS))
for train, tmpl, privs in SETS:
    bcell = tmpl.format("base_opd")
    base = {t: load(bcell, t) for t in TARGETS}
    for lbl, suf in privs:
        cell = tmpl.format(suf)
        cells = []
        prints = []
        for t in TARGETS:
            a, p = load(cell, t); da, dp = dl(a, base[t][0]), dl(p, base[t][1])
            cells.append((da, dp)); prints.append(f"a{da:+5.1f}/p{dp:+6.1f}")
        print(f"{train:11} {lbl:12} | " + "  ".join(f"{x:>13}" for x in prints))
        rows.append((train, lbl, cells))

# emit LaTeX
lines = [
    r"% Regenerated Table 6 (Olmo) from committed results/errorbars/ cells (own-peak base).",
    r"% ProverQA/ProofWriter = open-world; ProntoQA = closed-world (CWA). Deltas over no-priv base.",
    r"\begin{tabular}{ll cc cc cc}",
    r"\toprule",
    r" & & \multicolumn{2}{c}{\textbf{ProverQA}} & \multicolumn{2}{c}{\textbf{ProofWriter}} & \multicolumn{2}{c}{\textbf{ProntoQA}} \\",
    r"Trained on & Privilege & avg@8 & pass$^4$ & avg@8 & pass$^4$ & avg@8 & pass$^4$ \\",
    r"\midrule",
]
last = None
for train, lbl, cells in rows:
    left = train if train != last else ""
    last = train
    cellstr = " & ".join(f"{fmt(a)} & {fmt(p)}" for a, p in cells)
    lines.append(f"{left} & {lbl} & {cellstr} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
open("docs/table6_regen.tex", "w").write("\n".join(lines) + "\n")
print("\nwrote docs/table6_regen.tex")
