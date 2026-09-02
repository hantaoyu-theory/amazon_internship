"""Stage D: build results/pq2pronto_all.json + LaTeX 'ProverQA -> ProntoQA' rows from Vampire scores.
Reads a vamp_pass4 output JSON keyed by CELL name (qwen3_1.7b_seeing_<T>_<PRIV>_<M>) and peaks.tsv."""
import json, sys

VAMP = sys.argv[1] if len(sys.argv) > 1 else "results/pq2pronto_vamp.json"
PEAKS = sys.argv[2] if len(sys.argv) > 2 else "/opt/dlami/nvme/pq2pronto/peaks.tsv"
PREFIX = "qwen3_1.7b_seeing_"

vamp = json.load(open(VAMP))
peak = {}
for ln in open(PEAKS):
    ln = ln.strip()
    if not ln:
        continue
    c, p = ln.split("\t")
    peak[c] = int(p)

def parse(cell):
    toks = cell[len(PREFIX):].split("_")
    T, M = toks[0], toks[-1]
    PRIV = "_".join(toks[1:-1])
    return T, PRIV, M

# index: (T, PRIV, M) -> {vamp_pass4, vamp_acc, peak_step}
P4, ACC, PK = {}, {}, {}
allrec = {}
missing = []
for cell, v in vamp.items():
    T, PRIV, M = parse(cell)
    P4[(T, PRIV, M)] = v["vamp_pass4"]
    ACC[(T, PRIV, M)] = v["vamp_acc"]
    PK[(T, PRIV, M)] = peak.get(cell)
    allrec[f"{T}_{PRIV}_{M}"] = {"vamp_pass4": v["vamp_pass4"], "vamp_acc": v["vamp_acc"],
                                 "peak_step": peak.get(cell), "n": v.get("n")}

json.dump(allrec, open("results/pq2pronto_all.json", "w"), indent=1)

TEACHERS = [("1.7b", "1.7B"), ("4b", "4B"), ("8b", "8B")]
METHODS = [("sft", "CD"), ("opd", "OPCD")]
# column order: +Gold, +Unpars, +XOR, +∀-drop, +∀-scope, +Coref
DELTA_PRIVS = [("gold", "+Gold"), ("base_syntax", "+Unpars"), ("base_xor", "+XOR"),
               ("base_fadrop", "+∀-drop"), ("base_fascope", "+∀-scope"), ("base_coref", "+Coref")]
INSTR = ["base_syntax", "base_xor", "base_fadrop", "base_fascope", "base_coref"]  # 5 non-gold
ALL_PRIV = ["base", "gold"] + INSTR  # for Best (max absolute vamp_pass4)

def fdelta(x, bold=False):
    s = f"{x:+.1f}"
    return f"$\\textbf{{{s}}}$" if bold else f"${s}$"

# ---- raw table ----
print("=== RAW vamp_pass4 (rows=T x M, cols=priv) ; also vamp_acc in [] ===")
hdr = ["T", "M"] + [p for p, _ in [("base","base")] + DELTA_PRIVS]
print(f"{'T':5} {'M':4} | " + " ".join(f"{p:>12}" for p in ["base","gold","syntax","xor","fadrop","fascope","coref"]))
for tk, _ in TEACHERS:
    for mk, _ in METHODS:
        cells = []
        for pk in ["base","gold","base_syntax","base_xor","base_fadrop","base_fascope","base_coref"]:
            v = P4.get((tk, pk, mk))
            cells.append("   NA" if v is None else f"{v:5.1f}")
        print(f"{tk:5} {mk:4} | " + " ".join(f"{c:>12}" for c in cells))

# ---- LaTeX ----
print("\n=== LaTeX rows: ProverQA $\\to$ ProntoQA ===")
lines = []
for ti, (tk, tdisp) in enumerate(TEACHERS):
    for mi, (mk, mdisp) in enumerate(METHODS):
        base = P4.get((tk, "base", mk))
        deltas = []
        for pk, _ in DELTA_PRIVS:
            v = P4.get((tk, pk, mk))
            deltas.append(None if (v is None or base is None) else round(v - base, 1))
        # bold max delta (most positive) among the 6 delta cols
        valid = [(i, d) for i, d in enumerate(deltas) if d is not None]
        bmax = max(valid, key=lambda t: t[1])[0] if valid else -1
        dstr = [("$NA$" if d is None else fdelta(d, bold=(i == bmax))) for i, d in enumerate(deltas)]
        # Avg = mean of the 5 instruction deltas (cols 1..5 in DELTA_PRIVS)
        instr_d = [deltas[i] for i in range(1, 6) if deltas[i] is not None]
        avg = round(sum(instr_d) / len(instr_d), 1) if instr_d else None
        avgstr = "$NA$" if avg is None else f"${avg:+.1f}$"
        # Best = max absolute vamp_pass4 across base+gold+5 instr
        absvals = [P4.get((tk, pk, mk)) for pk in ALL_PRIV]
        absvals = [x for x in absvals if x is not None]
        best = max(absvals) if absvals else None
        beststr = "$NA$" if best is None else f"$\\textbf{{{best:.1f}}}$"
        first = f"\\multirow{{2}}{{*}}{{{tdisp}}}" if mi == 0 else ""
        row = f"{first:22} & {mdisp:4} & " + " & ".join(dstr) + f" & {avgstr} & {beststr} \\\\"
        lines.append(row)
    lines.append("\\hline")
print("\n".join(lines))
print("\nWROTE results/pq2pronto_all.json  (%d cells)" % len(allrec))
if len(allrec) != 42:
    print("WARNING: expected 42 cells, got %d" % len(allrec))
