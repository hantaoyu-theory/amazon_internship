"""Build tab:indomain-p4 LaTeX from results/qwen3_indomain_p4_vampire.json + diff vs the old table."""
import json
from statistics import mean

CACHE = "/home/ubuntu/hantaoyu/opsd_autoformal/results/qwen3_indomain_p4_vampire.json"
C = json.load(open(CACHE))

DS = ["ProverQA", "ProofWriter", "ProntoQA"]
TE = ["1.7b", "4b", "8b"]
ME = [("sft", "CD"), ("opd", "OPCD")]
# (priv key, column header)
COLS = [("gold", "+Gold"), ("base_syntax", "+Unpars"), ("base_xor", "+XOR"),
        ("base_fadrop", r"+$\forall$-drop"), ("base_fascope", r"+$\forall$-scope"),
        ("base_coref", "+Coref")]
INSTR = ["base_syntax", "base_xor", "base_fadrop", "base_fascope", "base_coref"]


def p4(ds, T, priv, M):
    v = C.get(f"{ds}|{T}|{priv}|{M}", {})
    return v.get("vamp_pass4") if v.get("roll_ok") else None


def row(ds, T, M):
    base = p4(ds, T, "base", M)
    d = {}
    for priv, _ in COLS:
        v = p4(ds, T, priv, M)
        d[priv] = None if (v is None or base is None) else round(v - base, 1)
    instr_d = [d[k] for k in INSTR if d[k] is not None]
    avg = round(mean(instr_d), 1) if instr_d else None
    vals = [base] + [p4(ds, T, priv, M) for priv, _ in COLS]
    vals = [x for x in vals if x is not None]
    best = round(max(vals), 1) if vals else None
    return base, d, avg, best


# ---- OLD table (Δ values; "--" = was missing). For the diff. ----
OLD = {
 ("ProverQA","1.7b","sft"):  dict(gold=15.4,base_syntax=0.3,base_xor=-1.0,base_fadrop=-1.9,base_fascope=-4.6,base_coref=3.3,avg=-0.8,best=40.1),
 ("ProverQA","1.7b","opd"):  dict(gold=16.3,base_syntax=1.7,base_xor=3.0,base_fadrop=2.1,base_fascope=2.8,base_coref=5.7,avg=3.1,best=38.7),
 ("ProverQA","4b","sft"):    dict(gold=14.7,base_syntax=6.8,base_xor=6.1,base_fadrop=-4.2,base_fascope=4.6,base_coref=5.6,avg=3.8,best=42.7),
 ("ProverQA","4b","opd"):    dict(gold=8.8,base_syntax=9.2,base_xor=5.8,base_fadrop=0.7,base_fascope=5.3,base_coref=13.1,avg=6.8,best=46.3),
 ("ProverQA","8b","sft"):    dict(gold=1.9,base_syntax=0.2,base_xor=4.2,base_fadrop=-5.4,base_fascope=-0.9,base_coref=4.3,avg=0.5,best=44.2),
 ("ProverQA","8b","opd"):    dict(gold=3.2,base_syntax=2.8,base_xor=3.7,base_fadrop=-3.1,base_fascope=0.1,base_coref=3.1,avg=1.3,best=47.7),
 ("ProofWriter","1.7b","sft"): dict(gold=36.7,base_syntax=2.4,base_xor=2.1,base_fadrop=15.4,base_fascope=2.0,base_coref=-1.9,avg=4.0,best=64.9),
 ("ProofWriter","1.7b","opd"): dict(gold=38.8,base_syntax=6.7,base_xor=5.1,base_fadrop=14.9,base_fascope=2.3,base_coref=1.2,avg=6.0,best=64.7),
 ("ProofWriter","4b","sft"):   dict(gold=10.9,base_syntax=5.7,base_xor=1.6,base_fadrop=10.0,base_fascope=2.2,base_coref=-1.4,avg=3.6,best=51.7),
 ("ProofWriter","4b","opd"):   dict(gold=5.0,base_syntax=5.8,base_xor=1.3,base_fadrop=17.3,base_fascope=0.9,base_coref=0.7,avg=5.2,best=70.5),
 ("ProofWriter","8b","sft"):   dict(gold=-2.3,base_syntax=0.3,base_xor=1.5,base_fadrop=0.0,base_fascope=-4.7,base_coref=-7.4,avg=-2.1,best=70.7),
 ("ProofWriter","8b","opd"):   dict(gold=-3.0,base_syntax=1.7,base_xor=1.9,base_fadrop=2.8,base_fascope=-1.0,base_coref=-4.9,avg=0.1,best=79.4),
 ("ProntoQA","1.7b","sft"):  dict(gold=18.7,base_syntax=-2.3,base_xor=-0.8,base_fadrop=2.2,base_fascope=-1.3,base_coref=-2.8,avg=-1.0,best=24.8),
 ("ProntoQA","1.7b","opd"):  dict(gold=28.7,base_syntax=-2.6,base_xor=-1.7,base_fadrop="--",base_fascope="--",base_coref="--",avg=-2.1,best=35.6),
 ("ProntoQA","4b","sft"):    dict(gold=-13.8,base_syntax=5.0,base_xor=-0.8,base_fadrop=3.3,base_fascope=-7.3,base_coref=-30.4,avg=-6.0,best=57.2),
 ("ProntoQA","4b","opd"):    dict(gold=4.8,base_syntax=3.3,base_xor=-1.3,base_fadrop=0.8,base_fascope=-2.7,base_coref=-27.3,avg=-5.4,best=72.1),
 ("ProntoQA","8b","sft"):    dict(gold=0.3,base_syntax=3.4,base_xor=1.0,base_fadrop=-3.4,base_fascope=-5.7,base_coref="--",avg=-1.2,best=63.5),
 ("ProntoQA","8b","opd"):    dict(gold=13.7,base_syntax=2.6,base_xor=-3.3,base_fadrop=-4.7,base_fascope=-4.7,base_coref="--",avg=-2.5,best=79.2),
}


def fmt(x):
    if x is None:
        return "--"
    if x == 0:
        x = 0.0  # kill negative zero
    return f"{x:+.1f}"


def build():
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering\small\setlength{\tabcolsep}{5pt}\renewcommand{\arraystretch}{1.3}")
    lines.append(r"\begin{tabular}{l l | c | c c c c c c | c}")
    lines.append(r"\hline")
    lines.append(r"Teacher & Algorithm & +Gold & +Unpars & +XOR & +$\forall$-drop & +$\forall$-scope & +Coref & Avg & Best \\")
    lines.append(r"\hline")
    for ds in DS:
        lines.append(r"\multicolumn{10}{l}{\textbf{" + ds + r"}} \\ \hline")
        for T in TE:
            Tlab = T.upper()
            for j, (M, Mlab) in enumerate(ME):
                base, d, avg, best = row(ds, T, M)
                dvals = [d[priv] for priv, _ in COLS]
                # bold most-positive delta among the 6 privilege columns
                bidx = max((i for i in range(len(dvals)) if dvals[i] is not None),
                           key=lambda i: dvals[i], default=None)
                cells = []
                for i, (priv, _) in enumerate(COLS):
                    s = fmt(d[priv])
                    if i == bidx and d[priv] is not None:
                        s = r"\textbf{" + s + "}"
                    cells.append(s)
                avgs = fmt(avg)
                bests = "--" if best is None else r"\textbf{" + f"{best:.1f}" + "}"
                lead = (r"\multirow{2}{*}{" + Tlab + "} & " if j == 0 else " & ")
                lines.append(lead + Mlab + " & " + " & ".join(cells) + f" & {avgs} & {bests} " + r"\\" +
                             ("" if j == 0 else r" \hline"))
    lines.append(r"\end{tabular}")
    lines.append(r"\caption{In-distribution pass$^4$ improvement over no-privilege (base) distillation on ProverQA, ProofWriter, and ProntoQA.}")
    lines.append(r"\label{tab:indomain-p4}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def diff():
    moved, filled, missing = [], [], []
    for ds in DS:
        for T in TE:
            for M, Mlab in ME:
                base, d, avg, best = row(ds, T, M)
                old = OLD[(ds, T, M)]
                for priv, hdr in COLS:
                    nv = d[priv]; ov = old[priv]
                    if nv is None:
                        missing.append(f"{ds} {T.upper()} {Mlab} {hdr}")
                        continue
                    if ov == "--":
                        filled.append(f"{ds} {T.upper()} {Mlab} {hdr}: -- -> {nv:+.1f}")
                    elif abs(nv - ov) > 0.5:
                        moved.append(f"{ds} {T.upper()} {Mlab} {hdr}: {ov:+.1f} -> {nv:+.1f} (Δ {nv-ov:+.1f})")
                # Best moves
                ob = old["best"]
                if best is not None and abs(best - ob) > 0.5:
                    moved.append(f"{ds} {T.upper()} {Mlab} Best: {ob:.1f} -> {best:.1f} (Δ {best-ob:+.1f})")
                oa = old["avg"]
                if avg is not None and abs(avg - oa) > 0.5:
                    moved.append(f"{ds} {T.upper()} {Mlab} Avg: {oa:+.1f} -> {avg:+.1f} (Δ {avg-oa:+.1f})")
    return moved, filled, missing


if __name__ == "__main__":
    print(build())
    print("\n\n===== DIFF vs previous table =====")
    moved, filled, missing = diff()
    print(f"\n-- MOVED >0.5 ({len(moved)}) --")
    for m in moved:
        print("  " + m)
    print(f"\n-- NEWLY FILLED ({len(filled)}) --")
    for m in filled:
        print("  " + m)
    print(f"\n-- STILL MISSING ({len(missing)}) --")
    for m in (missing or ["  (none)"]):
        print("  " + m)
