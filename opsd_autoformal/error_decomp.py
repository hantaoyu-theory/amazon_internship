#!/usr/bin/env python3
"""Error decomposition on ProverQA eval rollouts.

Buckets every WRONG rollout (answer_correct==False) into ONE category, priority-ordered
so the mechanism-relevant defects surface before generic ones:

  1 no_fol        no parseable ```fol``` block (extract_fol -> None; includes truncation)
  2 symbol_split  parsed, but the student's OWN fol reuses a symbol under >=2 cosmetic
                  spellings (lower+strip '_' collide, len>=4) -> the coreference-split /
                  "likes vs likes_" failure. Detected WITHOUT gold (internal inconsistency).
  3 xor_drop      parsed, no split, gold has more ⊕ than student (dropped/rewrote a ⊕)
  4 neg_mismatch  parsed, none above, |Δ¬| >= 1 vs gold
  5 quant_mismatch parsed, none above, ∀/∃ count differs vs gold
  6 residual      parsed, none of the surface defects -> semantic/grounding error
                  (sub-reported: how many are pred==Unknown, i.e. under-commitment)

Cross-cut (among ALL errors): predicted-answer distribution (Unknown / wrong-direction).
Marker counts reuse the exact block z3 scores (core.verify.extract_fol), positional join
rec[k*S .. k*S+S-1] == test[k]. Categories 2-5 are PROXIES (surface heuristics), reported
as lower bounds; 1 and the pred-distribution are exact.

  python3 error_decomp.py --rollout sft=... --rollout opd=... --rollout ladder=...
"""
import json, sys, os, re, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "core"))
from verify import extract_fol  # noqa: E402

BOUND = set("xyzwvutabcnmk")  # single-letter bound vars to ignore in symbol-split
IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def marks(prem, concl):
    t = "\n".join(prem) + ("\n" + concl if concl else "")
    return dict(xor=t.count("⊕"), neg=t.count("¬"), fa=t.count("∀"), ex=t.count("∃"))


def norm(w):
    return w.lower().replace("_", "")


def split_groups(prem, concl):
    t = "\n".join(prem) + ("\n" + concl if concl else "")
    raw = {w for w in IDENT.findall(t) if len(w) > 1 and w.lower() not in BOUND}
    g = {}
    for w in raw:
        g.setdefault(norm(w), set()).add(w)
    return {k: v for k, v in g.items() if len(v) > 1 and len(k) >= 4}


def decomp(path, T):
    recs = [json.loads(l) for l in open(path)]
    n = len(T)
    assert len(recs) % n == 0, f"{path}: {len(recs)} not divisible by {n}"
    S = len(recs) // n
    gm = [marks(r["gold_fol_premises"], r.get("gold_fol_conclusion", "") or "") for r in T]
    cats = ["no_fol", "symbol_split", "xor_drop", "neg_mismatch", "quant_mismatch", "residual"]
    C = {c: 0 for c in cats}                        # EXCLUSIVE priority buckets (sum == errors)
    I = {c: 0 for c in cats[:-1]}; I["clean"] = 0   # INDEPENDENT flags among errors (sum >= errors)
    n_err = n_ok = resid_unknown = 0
    err_pred = {"Unknown": 0, "wrong_dir": 0}
    for i, r in enumerate(recs):
        if r["answer_correct"]:
            n_ok += 1; continue
        n_err += 1
        pi = i // S
        prem, concl = extract_fol(r["full_text"])
        parsed = prem is not None
        pred = str(r.get("pred")); gold = str(r.get("gold_answer"))
        if pred == "Unknown" and gold in ("True", "False"):
            err_pred["Unknown"] += 1
        elif pred in ("True", "False") and pred != gold:
            err_pred["wrong_dir"] += 1
        sm = marks(prem, concl) if parsed else None
        sg = bool(split_groups(prem, concl)) if parsed else False
        f_xor = parsed and gm[pi]["xor"] > sm["xor"]
        f_neg = parsed and abs(sm["neg"] - gm[pi]["neg"]) >= 1
        f_qua = parsed and abs(sm["fa"] - gm[pi]["fa"]) + abs(sm["ex"] - gm[pi]["ex"]) >= 1
        # INDEPENDENT (overlapping) flags
        if not parsed:
            I["no_fol"] += 1
        else:
            hit = False
            for cond, key in ((sg, "symbol_split"), (f_xor, "xor_drop"),
                              (f_neg, "neg_mismatch"), (f_qua, "quant_mismatch")):
                if cond:
                    I[key] += 1; hit = True
            if not hit:
                I["clean"] += 1
        # EXCLUSIVE priority bucket
        if not parsed:
            C["no_fol"] += 1
        elif sg:
            C["symbol_split"] += 1
        elif f_xor:
            C["xor_drop"] += 1
        elif f_neg:
            C["neg_mismatch"] += 1
        elif f_qua:
            C["quant_mismatch"] += 1
        else:
            C["residual"] += 1
            if pred == "Unknown":
                resid_unknown += 1
    return dict(N=len(recs), S=S, n_ok=n_ok, n_err=n_err, C=C, I=I,
                resid_unknown=resid_unknown, err_pred=err_pred)


def report(name, d):
    print(f"\n### {name}   (N={d['N']}, {d['S']}/prob, correct={d['n_ok']}, errors={d['n_err']})")
    print("  EXCLUSIVE (priority no_fol>split>xor>neg>quant>residual, sums to errors):")
    print("    " + "   ".join(f"{c}={d['C'][c]}" for c in d["C"]))
    print(f"  INDEPENDENT (overlapping flags among errors, sum={sum(d['I'].values())} >= errors):")
    print("    " + "   ".join(f"{c}={d['I'][c]}" for c in d["I"]))
    ep = d["err_pred"]
    print(f"  cross-cut: under-commit(Unknown|gold TF)={ep['Unknown']}   wrong-dir={ep['wrong_dir']}   residual-Unknown={d['resid_unknown']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="data/proverqa_test.json")
    ap.add_argument("--rollout", action="append", required=True, help="name=path.jsonl")
    a = ap.parse_args()
    T = json.load(open(a.test))
    print(f"ProverQA test: {len(T)} problems")
    for spec in a.rollout:
        name, path = spec.split("=", 1)
        report(name, decomp(path, T))
