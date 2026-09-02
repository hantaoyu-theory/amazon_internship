#!/usr/bin/env python3
"""Vampire-consistent error-decomposition table (ProverQA). Same columns/buckets as err_table.py,
but answer-correct — Acc, #Wrong, AND the wrong-SET that gets bucketed — is decided by VAMPIRE
(verdict_e), not z3, so it matches the reported Vampire accuracy. The 1.7B base row uses the FRESH
current-protocol rollout (BARE/8192/temp-0.7/8-sample), not the stale 2026-07-27 z3 file.

Usage: FOL_PROVER=./bin/vampire python3 err_table_vamp.py '<json {cell:path}>'"""
import json, sys, os
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "core"))
from verify import extract_fol
from fol_to_tptp import verdict_e
from err_table import prec_flags, marks, split_groups, ORDER, HEAD


def vamp_correct(row):
    g = str(row.get("gold_answer")); prem, concl = extract_fol(row.get("full_text", ""))
    if concl is None:
        return 0
    try:
        v, _ = verdict_e(prem, concl, timeout=3); return int(str(v) == g)
    except Exception:
        return 0


def decomp(path, T):
    recs = [json.loads(l) for l in open(path)]
    n = len(T); assert len(recs) % n == 0, f"{path}: {len(recs)} not divisible by {n}"
    S = len(recs) // n
    gm = [marks(r["gold_fol_premises"], r.get("gold_fol_conclusion", "") or "") for r in T]
    with ProcessPoolExecutor(max_workers=160) as ex:
        vc = list(ex.map(vamp_correct, recs, chunksize=8))
    B = dict(unparseable=0, coref=0, xor2or=0, fa_par=0, xor_par=0, fa_miss=0)
    n_err = n_ok = 0
    for i, r in enumerate(recs):
        if vc[i]:
            n_ok += 1; continue
        n_err += 1; pi = i // S
        prem, concl = extract_fol(r["full_text"])
        if prem is None:
            B["unparseable"] += 1; continue
        sm = marks(prem, concl); g = gm[pi]
        if split_groups(prem, concl):
            B["coref"] += 1
        if g["xor"] > sm["xor"]:
            B["xor2or"] += 1
        if sm["fa"] < g["fa"]:
            B["fa_miss"] += 1
        fp, xp = prec_flags(prem, concl)
        if fp and sm["fa"] > 0:
            B["fa_par"] += 1
        if xp and sm["xor"] >= g["xor"] and g["xor"] > 0:
            B["xor_par"] += 1
    return dict(N=len(recs), n_ok=n_ok, n_err=n_err, acc=100 * n_ok / len(recs), B=B)


if __name__ == "__main__":
    T = json.load(open("data/proverqa_test.json"))
    cells = json.loads(sys.argv[1])
    rows = []
    for name, path in cells.items():
        if not os.path.exists(path):
            print(f"  MISSING {name}: {path}", file=sys.stderr); continue
        rows.append((name, decomp(path, T)))
    json.dump({name: {"acc": d["acc"], "n_err": d["n_err"], "N": d["N"], "B": d["B"]}
               for name, d in rows}, open("/tmp/errtab_vamp_results.json", "w"), indent=1)
    w = max((len(n) for n, _ in rows), default=12) + 1
    hdr = f"{'cell':<{w}}{'Vamp Acc':>9}{'#Wrong':>8}" + "".join(f"{HEAD[k]:>13}" for k in ORDER)
    print(hdr); print("-" * len(hdr))
    for name, d in rows:
        # each bucket entry = # rollouts (of N=2400) that are BOTH wrong AND exhibit the issue
        print(f"{name:<{w}}{d['acc']:>8.1f}%{d['n_err']:>8}" + "".join(f"{d['B'][k]:>13}" for k in ORDER))
    print(f"\n(Vampire verdicts throughout; each bucket = #rollouts that are WRONG AND show the issue, "
          f"out of N={rows[0][1]['N'] if rows else 2400} total. Independent/overlapping flags. base = FRESH 8-sample.)")
