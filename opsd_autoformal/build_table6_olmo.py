#!/usr/bin/env python3
"""ALL-VAMPIRE regeneration of Table 6 (Olmo3-32B->7B, pass^4/avg@8 improvement over base OPCD),
from committed error-bar JSONs in results/errorbars/ (Vampire) + the 6 Vampire-CWA ProntoQA
cells scored in this session. Every cell used here is a committed file, so it is fully reproducible.

IMPORTANT solver note: the paper's Table 6 in the draft uses z3 for the ProverQA/ProofWriter
IN-DOMAIN cells (committed in run_metrics/olmo3_*/checkpoint/*/soft/seed1/stats.json:
metrics.z3_acc / metrics.pass4) -- those reconstruct the draft EXACTLY (e.g. PW base 78.5/54.4,
gold 92.1/81.2, fadrop 93.1/83.6). This script instead scores those cells with Vampire (from the
error-bar rollouts), which reads ProofWriter in-domain HIGHER than z3 (base pass^4 65.8 vs 54.4),
so the in-domain gold/instruction gains here are SMALLER than the draft. The ->ProntoQA (CWA)
column matches the draft either way. Use this table if you want Table 6 scored with the SAME solver
(Vampire) as Tables 1/5/7; keep the draft's numbers if you want the z3 in-domain values.
ProverQA/ProofWriter targets = open-world (ow); ProntoQA target = closed-world (cwa). Deltas are
over the no-privilege base of the same trained-on set, at each cell's own in-domain peak checkpoint.
Emits docs/table6_regen.tex and prints the table. Run: python3 build_table6_olmo.py"""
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
    r"% ALL-VAMPIRE Table 6 (Olmo) from committed results/errorbars/ cells + 6 Vampire-CWA ProntoQA cells.",
    r"% NOTE: draft Table 6 in-domain uses z3 (run_metrics stats.json, reconstructs draft exactly);",
    r"% this Vampire version reads ProofWriter in-domain higher, so in-domain gains are smaller here.",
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
