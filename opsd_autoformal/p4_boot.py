#!/usr/bin/env python3
"""Per-problem pass^4 + bootstrap error bar for ONE eval-rollout jsonl.

Reuses the repo's Vampire extraction+scoring (core/verify.extract_fol + core/fol_to_tptp.verdict_e,
timeout=3) EXACTLY as ow_p4.py / cwa_p4.py / pos_p4.py do, but:
  1. groups the 2400 rows POSITIONALLY into 300 problems (consecutive blocks of 8) -- NOT by `id`
     (ProverQA ids are non-unique), matching pos_p4.py / eval.py,
  2. computes per-problem c_i = #Vampire-correct of 8 and pass4_i = C(c_i,4)/C(8,4),
  3. reports mean pass^4 (x100), SE = 100*std(pass4_i, ddof=1)/sqrt(n),
     and a bootstrap-over-problems 95% CI (resample n problems w/ replacement, B iters, 2.5/97.5 pctile),
  4. saves per-problem arrays (c_i, pass4_i) + summary to --out json.

MODE (ow|cwa) matches ow_p4.py (open-world: Unknown stays Unknown; ProverQA/ProofWriter targets)
and cwa_p4.py (closed-world: not-provable => False; ProntoQA target).

The `difficulty` field is the DATASET discriminator (verified): {easy,medium,hard}->ProverQA,
proofwriter->ProofWriter, prontoqa->ProntoQA. --expect-target asserts file homogeneity/target match.

  FOL_PROVER=./bin/vampire python3 p4_boot.py <rollout.jsonl> --mode ow|cwa --out results/errorbars/<cell>__<target>.json \
      [--expect-target ProverQA|ProofWriter|ProntoQA] [--cell NAME] [--peak-step N] [--workers 180] [--boot 2000] [--seed 0]
"""
import json, sys, os, argparse
from math import comb, sqrt
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "core"))
from verify import extract_fol            # noqa: E402
from fol_to_tptp import verdict_e         # noqa: E402

# difficulty value -> dataset
_DIFF2DS = {"easy": "ProverQA", "medium": "ProverQA", "hard": "ProverQA",
            "proofwriter": "ProofWriter", "prontoqa": "ProntoQA"}


def diff_to_ds(d):
    return _DIFF2DS.get(str(d).strip().lower(), f"?{d}")


def score_one(args):
    """(row_index, MODE, gold, full_text) -> (row_index, correct_int). Mirrors pos_p4.one()."""
    idx, mode, gold, ft = args
    prem, concl = extract_fol(ft or "")
    if concl is None:
        v = None
    else:
        try:
            v, _ = verdict_e(prem, concl, timeout=3)
        except Exception:
            v = None
    sv = str(v)
    if mode == "cwa":
        pred = sv if sv in ("True", "False") else "False"
    else:
        pred = sv
    return idx, int(pred == str(gold))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rollout")
    ap.add_argument("--mode", choices=["ow", "cwa"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect-target", default=None)
    ap.add_argument("--cell", default=None)
    ap.add_argument("--train-ds", default=None, help="dataset the adapter was trained on (disambiguates base/gold cells)")
    ap.add_argument("--peak-step", default=None)
    ap.add_argument("--source-uri", default=None)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("W", 180)))
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.rollout) if l.strip()]
    n_rows = len(rows)
    assert n_rows % 8 == 0, f"{a.rollout}: {n_rows} rows not divisible by 8"

    # difficulty homogeneity / target verification
    import collections
    diffc = collections.Counter(str(r.get("difficulty")) for r in rows)
    dsc = collections.Counter(diff_to_ds(r.get("difficulty")) for r in rows)
    datasets = set(dsc)
    if len(datasets) != 1:
        print(f"[WARN] mixed datasets in file: {dict(dsc)}", file=sys.stderr)
    file_ds = dsc.most_common(1)[0][0]
    if a.expect_target and file_ds != a.expect_target:
        print(f"[WARN] expected target {a.expect_target} but file difficulty says {file_ds} "
              f"(difficulty counts={dict(diffc)})", file=sys.stderr)

    tasks = [(i, a.mode, rows[i].get("gold_answer"), rows[i].get("full_text", "")) for i in range(n_rows)]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(score_one, tasks, chunksize=4))
    correct = [0] * n_rows
    for i, c in res:
        correct[i] = c

    n_prob = n_rows // 8
    c_i = [sum(correct[p * 8:(p + 1) * 8]) for p in range(n_prob)]
    pass4_i = [comb(c, 4) / comb(8, 4) for c in c_i]

    avg8 = 100.0 * sum(correct) / n_rows
    mean_p4 = 100.0 * sum(pass4_i) / n_prob
    # sample std (ddof=1) -> proper standard error of the mean
    mu = sum(pass4_i) / n_prob
    var = sum((x - mu) ** 2 for x in pass4_i) / (n_prob - 1)
    se = 100.0 * sqrt(var) / sqrt(n_prob)

    # bootstrap over problems
    import random
    rng = random.Random(a.seed)
    boot_means = []
    for _ in range(a.boot):
        s = 0.0
        for _ in range(n_prob):
            s += pass4_i[rng.randrange(n_prob)]
        boot_means.append(100.0 * s / n_prob)
    boot_means.sort()
    lo = boot_means[int(0.025 * a.boot)]
    hi = boot_means[int(0.975 * a.boot)]

    out = {
        "cell": a.cell, "train_ds": a.train_ds, "source_file": os.path.abspath(a.rollout),
        "source_uri": a.source_uri,
        "mode": a.mode, "target_dataset": file_ds, "expect_target": a.expect_target,
        "peak_step": a.peak_step, "difficulty_counts": dict(diffc),
        "n_rows": n_rows, "n_problems": n_prob,
        "avg8": round(avg8, 2), "mean_pass4": round(mean_p4, 2),
        "se": round(se, 3), "ci95_lo": round(lo, 2), "ci95_hi": round(hi, 2),
        "boot_iters": a.boot, "boot_seed": a.seed,
        "c_i": c_i, "pass4_i": [round(x, 6) for x in pass4_i],
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"))
    print(f"MODE={a.mode} target={file_ds} n_prob={n_prob} avg8={avg8:.1f} "
          f"mean_pass4={mean_p4:.2f} SE={se:.3f} CI95=[{lo:.2f},{hi:.2f}] -> {a.out}", flush=True)
    # machine-readable summary line (for the driver to parse)
    print("SUMMARY_JSON " + json.dumps({
        "cell": a.cell, "target": file_ds, "mode": a.mode, "peak_step": a.peak_step,
        "mean_pass4": round(mean_p4, 2), "se": round(se, 3),
        "ci_lo": round(lo, 2), "ci_hi": round(hi, 2), "avg8": round(avg8, 2),
        "n_problems": n_prob, "out": os.path.abspath(a.out)}), flush=True)


if __name__ == "__main__":
    main()
