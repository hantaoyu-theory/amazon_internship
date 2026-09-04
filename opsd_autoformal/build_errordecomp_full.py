#!/usr/bin/env python3
"""Regenerate the full error-decomposition data (base Qwen3-1.7B + OPCD cells for 4B/8B teachers
x {no-priv, gold, matched instruction}) with err6_cwa.py (Vampire; ProntoQA CWA), on the 2400
eval rollouts. Writes:
  results/errordecomp_cells.json   -- raw absolute percentages per cell (Acc + 6 error types)
  docs/errordecomp_delta_full.tex  -- 4B+8B Delta-vs-base table (appendix Table 10)
Run: FOL_PROVER=./bin/vampire python3 build_errordecomp_full.py"""
import json, os, subprocess, re
PY = "/home/ubuntu/hantaoyu/.venv/bin/python"
R = "/opt/dlami/nvme/vamp_p4/rollouts"
COLS = ["acc", "Unpars", "XOR", "fa-drop", "fa-scope", "Coref", "Sem"]
# per dataset: test file, cwa flag, matched-instruction rollout tag, and the base-1.7B rollout
DS = {
 "ProverQA":   dict(test="data/proverqa_test.json",       cwa=False, m="base_coref",
                    base="results/eval_base17_pq_bare8192.jsonl"),
 "ProofWriter":dict(test="data/proofwriter_gold_test.json",cwa=False, m="base_fadrop",
                    base="results/eval_base17_pw_bare8192.jsonl"),
 "ProntoQA":   dict(test="data/prontoqa_test.json",        cwa=True,  m="base_syntax",
                    base="results/eval_base_pronto16k.jsonl"),
}
def run(cells, test, cwa):
    cmd = [PY, "err6_cwa.py", json.dumps(cells), "--test", test, "--workers", "160"] + (["--cwa"] if cwa else [])
    out = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "FOL_PROVER": "./bin/vampire"}).stdout
    res = {}
    for line in out.splitlines():
        t = line.split()
        if len(t) >= 9 and re.match(r"^[-+]?\d", t[1]):
            res[t[0]] = [float(x) for x in t[1:8]]
    return res

raw = {}
for ds, cfg in DS.items():
    ds_short = {"ProverQA": "ProverQA", "ProofWriter": "ProofWriter", "ProntoQA": "ProntoQA"}[ds]
    cells = {"base": cfg["base"]}
    for T in ("4b", "8b"):
        cells[f"{T}_base"] = f"{R}/{ds_short}_{T}_base_opd.jsonl"
        cells[f"{T}_gold"] = f"{R}/{ds_short}_{T}_gold_opd.jsonl"
        cells[f"{T}_m"]    = f"{R}/{ds_short}_{T}_{cfg['m']}_opd.jsonl"
    r = run(cells, cfg["test"], cfg["cwa"])
    raw[ds] = r
    print(ds, {k: r.get(k) for k in cells})

json.dump({"columns": COLS,
           "note": "Absolute % of 2400 eval rollouts tripping each error (Acc=avg@8). "
                   "err6_cwa.py + Vampire; ProntoQA under CWA. base = no-distillation Qwen3-1.7B; "
                   "4b/8b = OPCD with that teacher; _m = matched instruction "
                   "(coref/ProverQA, fadrop/ProofWriter, syntax/ProntoQA).",
           "cells": raw}, open("results/errordecomp_cells.json", "w"), indent=1)
print("\nwrote results/errordecomp_cells.json")

# ---- emit 4B+8B Delta table (appendix Table 10) ----
MLAB = {"ProverQA": r"+Coref", "ProofWriter": r"+$\forall$drop", "ProntoQA": r"+Unp."}
def d(ds, cell): return [round(raw[ds][cell][i] - raw[ds]["base"][i], 1) for i in range(7)]
def cs(x, b=False):
    s = "0.0" if abs(x) < 0.05 else f"{x:+.1f}"
    return r"\textbf{" + s + "}" if b else s
hdr = (r"Data & Tch. & Priv. & Acc\,$\uparrow$ & Unp.\,$\downarrow$ & XOR\,$\downarrow$ & "
       r"$\forall$drop\,$\downarrow$ & $\forall$scp\,$\downarrow$ & Coref\,$\downarrow$ & Sem\,$\downarrow$ \\")
P = [r"\begin{table}[t]", r"\centering\footnotesize\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.1}",
     r"\begin{tabular}{@{}l l l | c | cccccc@{}}", r"\hline", hdr, r"\hline"]
for ds in ("ProverQA", "ProofWriter", "ProntoQA"):
    first_ds = True
    for T, Tlab in (("4b", "4B"), ("8b", "8B")):
        accs = {p: d(ds, f"{T}_{p}")[0] for p in ("base", "gold", "m")}
        best = max(accs, key=accs.get)
        first_T = True
        for p, lab in (("base", "None"), ("gold", "+Gold"), ("m", MLAB[ds])):
            vals = d(ds, f"{T}_{p}"); row = [cs(vals[0], p == best)] + [cs(v) for v in vals[1:]]
            dcell = r"\multirow{6}{*}{" + ds + "}" if first_ds else ""
            tcell = r"\multirow{3}{*}{" + Tlab + "}" if first_T else ""
            P.append(f"{dcell} & {tcell} & {lab} & " + " & ".join(row) + r" \\")
            first_ds = False; first_T = False
        if T == "4b": P.append(r"\cline{2-10}")
    P.append(r"\hline")
P += [r"\end{tabular}",
      r"\caption{Change ($\Delta$, percentage points) in the error decomposition after OPCD "
      r"(Qwen3-4B and Qwen3-8B teachers), relative to the no-distillation Qwen3-1.7B student "
      r"(Table~\ref{tab:errordecomp-1p7b}), on the same 2400 evaluation rollouts. All entries are "
      r"deltas from that base. $\uparrow$: higher is better (Acc); $\downarrow$: lower is better. "
      r"\textbf{Bold} = highest $\Delta$Acc per teacher block. ProntoQA under CWA; all Vampire.}",
      r"\label{tab:errordecomp-delta-full}", r"\end{table}"]
open("docs/errordecomp_delta_full.tex", "w").write("\n".join(P) + "\n")
print("wrote docs/errordecomp_delta_full.tex")
