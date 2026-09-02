#!/usr/bin/env python3
"""XOR (⊕) retention readout on ProverQA eval rollouts.

The Gap-2 experiment asks: does adding the verbatim hint "You should translate XOR
relationship into ⊕." to the 8B gold SFT trace make the 1.7B student actually EMIT ⊕
where the gold FOL uses it? build_iclr_stats.py does NOT compute this — this does.

Metrics (computed on the PEAK-checkpoint rollouts, ProverQA-300 x 8 samples):
  * XOR-gold problem    : gold_fol has >=1 ⊕  (266/300 in proverqa_test.json)
  * ⊕-retention (rollout): fraction of rollouts on XOR-gold problems whose FINAL
                           ```fol``` block (as z3 sees it) contains >=1 ⊕
  * ⊕-count recovery    : sum(student ⊕) / sum(gold ⊕) over XOR-gold rollouts — catches
                          partial drops (gold has 3 ⊕, student emits 1)
  * z3 acc | XOR-gold   : answer_correct rate on XOR-gold rollouts
  * spurious-⊕ rate     : fraction of NON-XOR-gold rollouts that emit a ⊕ (the cost side)
Sanity: z3 acc over ALL rollouts must match the reported table z3_acc — validates the
positional test-join + block extraction against the official scoring pipeline.

  python3 xor_readout.py --rollout base=results/iclr/eval_iclr_gold_sft_8b_s400.jsonl \
                         --rollout xor=results/iclr/eval_iclr_gold_xor_sft_8b_s<peak>.jsonl
"""
import json, sys, os, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "core"))
from verify import extract_fol  # noqa: E402  (core/ on path so verify's flat `from fol_to_smt` resolves)


def load_test(path):
    T = json.load(open(path))
    gx = []  # per-problem gold ⊕ count, in test-file order (== rollout problem order)
    for r in T:
        c = sum(p.count('⊕') for p in r['gold_fol_premises'])
        c += str(r.get('gold_fol_conclusion', '')).count('⊕')
        gx.append(c)
    return T, gx


def student_xor(full_text):
    """(#⊕ in the student's FINAL fol block, parseable?) — same block z3 scores."""
    prem, concl = extract_fol(full_text)
    if prem is None:
        return 0, False
    n = sum(p.count('⊕') for p in prem) + (concl.count('⊕') if concl else 0)
    return n, True


def analyze(rollout_file, gx):
    recs = [json.loads(l) for l in open(rollout_file)]
    n = len(gx)
    assert len(recs) == n * 8, f"{rollout_file}: {len(recs)} recs != {n}*8 (positional join broken)"
    S = dict(xr=0, ret=0, sxsum=0, gxsum=0, z3x=0, z3all=0, spur=0, nonx=0, noblock=0)
    for i, r in enumerate(recs):
        pi = i // 8  # problem-major ordering, verified: rec[8k..8k+7] == test[k]
        sx, ok = student_xor(r["full_text"])
        if not ok:
            S["noblock"] += 1
        S["z3all"] += int(r["answer_correct"])
        if gx[pi] > 0:
            S["xr"] += 1
            if sx > 0:
                S["ret"] += 1
            S["sxsum"] += sx
            S["gxsum"] += gx[pi]
            S["z3x"] += int(r["answer_correct"])
        else:
            S["nonx"] += 1
            if sx > 0:
                S["spur"] += 1
    return S, len(recs)


def report(name, S, N):
    print(f"\n### {name}")
    print(f"  z3 acc (ALL {N} rollouts) : {100*S['z3all']/N:5.1f}%   <- must match table z3_acc")
    print(f"  XOR-gold rollouts         : {S['xr']} ({S['xr']//8} problems x8)")
    print(f"  ⊕-retention (>=1 ⊕)       : {100*S['ret']/S['xr']:5.1f}%   ({S['ret']}/{S['xr']})")
    print(f"  ⊕-count recovery          : {100*S['sxsum']/S['gxsum']:5.1f}%   (student {S['sxsum']} / gold {S['gxsum']})")
    print(f"  z3 acc | XOR-gold         : {100*S['z3x']/S['xr']:5.1f}%")
    if S["nonx"]:
        print(f"  spurious-⊕ (non-XOR)      : {100*S['spur']/S['nonx']:5.1f}%   ({S['spur']}/{S['nonx']})")
    else:
        print("  spurious-⊕ (non-XOR)      : n/a (no non-XOR problems)")
    print(f"  no parseable ```fol```    : {100*S['noblock']/N:5.1f}%   ({S['noblock']}/{N})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="data/proverqa_test.json")
    ap.add_argument("--rollout", action="append", required=True,
                    help="name=path.jsonl (repeatable)")
    a = ap.parse_args()
    T, gx = load_test(a.test)
    print(f"XOR-gold problems: {sum(1 for c in gx if c>0)}/{len(gx)}  (total gold ⊕ = {sum(gx)})")
    for spec in a.rollout:
        name, path = spec.split("=", 1)
        S, N = analyze(path, gx)
        report(name, S, N)
