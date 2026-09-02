"""Assemble tab:indomain-p4 with ProntoQA re-scored under CWA (16384 for 4B/8B-CD, 8192 else).
ProverQA/ProofWriter blocks copied verbatim from the current (open-world) table. Emits LaTeX + diff."""
import json
from statistics import mean

CWA = json.load(open("/home/ubuntu/hantaoyu/opsd_autoformal/results/qwen3_indomain_p4_prontoCWA_full.json"))

TE = ["1.7b", "4b", "8b"]
ME = [("sft", "CD"), ("opd", "OPCD")]
COLS = ["gold", "base_syntax", "base_xor", "base_fadrop", "base_fascope", "base_coref"]
INSTR = ["base_syntax", "base_xor", "base_fadrop", "base_fascope", "base_coref"]
ALL7 = ["base"] + COLS

def cwa_p4(T, priv, M):
    return CWA[f"ProntoQA|{T}|{priv}|{M}"]["cwa_pass4"]

def fmt(x):
    if x is None: return "--"
    if x == 0: x = 0.0
    return f"{x:+.1f}"

# ---- ProntoQA CWA rows ----
def pronto_row(T, M):
    base = cwa_p4(T, "base", M)
    d = {p: round(cwa_p4(T, p, M) - base, 1) for p in COLS}
    avg = round(mean(d[p] for p in INSTR), 1)
    best = round(max(cwa_p4(T, p, M) for p in ALL7), 1)
    return base, d, avg, best

def build_pronto_latex():
    lines = []
    for T in TE:
        for j, (M, Mlab) in enumerate(ME):
            base, d, avg, best = pronto_row(T, M)
            dvals = [d[p] for p in COLS]
            bidx = max(range(len(dvals)), key=lambda i: dvals[i])
            cells = []
            for i, p in enumerate(COLS):
                s = fmt(d[p])
                if i == bidx: s = r"\textbf{" + s + "}"
                cells.append(s)
            bests = r"\textbf{" + f"{best:.1f}" + "}"
            lead = (r"\multirow{2}{*}{" + T.upper() + "} & " if j == 0 else " & ")
            tail = "" if j == 0 else r" \hline"
            lines.append(lead + Mlab + " & " + " & ".join(cells) + f" & {fmt(avg)} & {bests} " + r"\\" + tail)
    return "\n".join(lines)

# verbatim ProverQA + ProofWriter blocks (open-world; copied from current table)
PROVERQA = r"""\multirow{2}{*}{1.7B} & CD & \textbf{+15.4} & +0.3 & -1.0 & -2.0 & -4.7 & +3.3 & -0.8 & \textbf{40.1} \\
 & OPCD & \textbf{+16.3} & +1.7 & +3.0 & +2.1 & +3.0 & +5.7 & +3.1 & \textbf{38.7} \\ \hline
\multirow{2}{*}{4B} & CD & \textbf{+14.7} & +6.8 & +6.2 & -4.2 & +4.6 & +5.6 & +3.8 & \textbf{42.7} \\
 & OPCD & +8.8 & +9.2 & +5.7 & +0.6 & +5.3 & \textbf{+13.0} & +6.8 & \textbf{46.2} \\ \hline
\multirow{2}{*}{8B} & CD & +1.9 & +0.2 & +4.2 & -5.4 & -1.0 & \textbf{+4.3} & +0.5 & \textbf{44.2} \\
 & OPCD & +3.2 & +2.9 & \textbf{+3.9} & -3.1 & +0.3 & +3.3 & +1.5 & \textbf{47.7} \\ \hline"""

PROOFWRITER = r"""\multirow{2}{*}{1.7B} & CD & \textbf{+36.7} & +2.3 & +0.6 & +15.2 & +2.0 & -1.9 & +3.6 & \textbf{64.9} \\
 & OPCD & \textbf{+38.7} & +6.7 & +4.1 & +14.8 & +2.3 & +1.2 & +5.8 & \textbf{64.6} \\ \hline
\multirow{2}{*}{4B} & CD & \textbf{+10.6} & +5.5 & +1.6 & +10.0 & +2.2 & -1.4 & +3.6 & \textbf{51.4} \\
 & OPCD & +5.0 & +5.7 & +1.2 & \textbf{+17.1} & +0.9 & +0.5 & +5.1 & \textbf{70.3} \\ \hline
\multirow{2}{*}{8B} & CD & -2.1 & +0.5 & \textbf{+0.9} & +0.1 & -4.6 & -7.4 & -2.1 & \textbf{70.7} \\
 & OPCD & -2.7 & +2.0 & +2.0 & \textbf{+3.0} & -0.7 & -4.8 & +0.3 & \textbf{79.3} \\ \hline"""

def build_table():
    L = []
    L.append(r"\begin{table}[t]")
    L.append(r"\centering\small\setlength{\tabcolsep}{5pt}\renewcommand{\arraystretch}{1.3}")
    L.append(r"\begin{tabular}{l l | c | c c c c c c | c}")
    L.append(r"\hline")
    L.append(r"Teacher & Algorithm & +Gold & +Unpars & +XOR & +$\forall$-drop & +$\forall$-scope & +Coref & Avg & Best \\")
    L.append(r"\hline")
    L.append(r"\multicolumn{10}{l}{\textbf{ProverQA}} \\ \hline")
    L.append(PROVERQA)
    L.append(r"\multicolumn{10}{l}{\textbf{ProofWriter}} \\ \hline")
    L.append(PROOFWRITER)
    L.append(r"\multicolumn{10}{l}{\textbf{ProntoQA}} \\ \hline")
    L.append(build_pronto_latex())
    L.append(r"\end{tabular}")
    L.append(r"\caption{In-distribution pass$^4$ improvement over no-privilege (base) distillation on ProverQA, ProofWriter, and ProntoQA. ProntoQA re-scored under the closed-world assumption (not-provable $\Rightarrow$ False); 4B/8B CD cells use 16384-token rollouts.}")
    L.append(r"\label{tab:indomain-p4}")
    L.append(r"\end{table}")
    return "\n".join(L)

# ---- DIFF: old open-world Δ (current table) -> new CWA Δ ----
OLD_OW = {  # (T, M): dict of priv Δ + avg + best (open-world, from current table)
 ("1.7b","sft"): dict(gold=18.5, base_syntax=-2.6, base_xor=-0.8, base_fadrop=1.3, base_fascope=-1.3, base_coref=-3.8, avg=-1.4, best=24.6),
 ("1.7b","opd"): dict(gold=30.0, base_syntax=-1.5, base_xor=0.1,  base_fadrop=2.9, base_fascope=0.8,  base_coref=-2.5, avg=0.0,  best=35.1),
 ("4b","sft"):   dict(gold=-13.7,base_syntax=4.9,  base_xor=-0.9, base_fadrop=3.1, base_fascope=-7.8, base_coref=-30.3,avg=-6.2, best=57.0),
 ("4b","opd"):   dict(gold=5.8,  base_syntax=4.3,  base_xor=-0.5, base_fadrop=1.5, base_fascope=-1.8, base_coref=-26.4,avg=-4.6, best=72.1),
 ("8b","sft"):   dict(gold=2.6,  base_syntax=5.7,  base_xor=3.3,  base_fadrop=-1.2,base_fascope=-3.4, base_coref=-13.1,avg=-1.7, best=63.5),
 ("8b","opd"):   dict(gold=13.5, base_syntax=-1.2, base_xor=-3.3, base_fadrop=-5.0,base_fascope=-4.7, base_coref=-8.6, avg=-4.6, best=79.0),
}
HDR = {"gold":"Gold","base_syntax":"Unpars","base_xor":"XOR","base_fadrop":"F-drop","base_fascope":"F-scope","base_coref":"Coref"}

def build_diff():
    out = []
    for T in TE:
        for M, Mlab in ME:
            base, d, avg, best = pronto_row(T, M)
            old = OLD_OW[(T, M)]
            is16 = (T in ("4b","8b") and M == "sft")
            tag = "  [16384]" if is16 else "  [8192]"
            out.append(f"--- ProntoQA {T.upper()} {Mlab}{tag}  (base CWA p4 = {base}) ---")
            for p in COLS:
                out.append(f"    {HDR[p]:8s}: OW {old[p]:+.1f}  ->  CWA {d[p]:+.1f}   (moved {d[p]-old[p]:+.1f})")
            out.append(f"    {'Avg':8s}: OW {old['avg']:+.1f}  ->  CWA {avg:+.1f}   (moved {avg-old['avg']:+.1f})")
            out.append(f"    {'Best':8s}: OW {old['best']:.1f}   ->  CWA {best:.1f}    (moved {best-old['best']:+.1f})")
    return "\n".join(out)

if __name__ == "__main__":
    print(build_table())
    print("\n\n================ ProntoQA DIFF: open-world Delta  ->  CWA Delta ================\n")
    print(build_diff())
