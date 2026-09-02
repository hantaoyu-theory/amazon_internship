#!/usr/bin/env python3
"""PW & FOLIO tables as mean ± sigma over the 8 eval samples (single seed, T=0.7).

Same orientation as render_privilege_tables.py: one table per (student, teacher),
ROWS = privilege {base, vocab, gold} (weak->strong), COLS = algorithm {sft, DPS, opd}.
Each cell prints  mean ± sigma  where the mean is the reported accuracy (the eval
protocol's "8-seed average") and sigma is the SAMPLE std (ddof=1) across the 8
per-problem-set sample accuracies -- i.e. decoding variance at T=0.7. This is the
only within-run variance available (the runs are single-seed).

The per-sample arrays are NOT stored in stats.json (only z3_per_sample is), so we
recompute from the eval rollouts: local results/iclr/ for this run's vocab cells,
else streamed READ-ONLY from the S3 registry and parsed without keeping the jsonl.
Computed per-sample arrays (tiny) are cached to /tmp so re-runs never re-download.
Local reporting helper only -- it never writes to S3.

Usage:
    python render_pm_sigma.py                         # student 1.7b, teachers 1.7b 4b 8b
    python render_pm_sigma.py --teachers 4b
    python render_pm_sigma.py --student 4b --teachers 4b 8b 14b 32b
"""
import argparse, json, os, subprocess, statistics, collections

REG = "s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_proverqa_newprompt"
REGION = "eu-south-1"
LOCAL_DIR = "/home/ubuntu/opsd_autoformal/results/iclr"        # this run's vocab rollouts
PRIVS = ["base", "vocab", "gold"]                              # rows: weak -> strong
METHODS = [("sft", "sft"), ("ladder", "DPS"), ("opd", "opd")]  # (internal key, column label)
DATASETS = [("pw", "ProofWriter"), ("folio", "FOLIO")]


def cellname(s, t, p, m):
    return f"qwen3_{s}_seeing_{t}_{p}_{m}"


def _persample(lines):
    """answer_correct grouped by sample index -> [acc% per sample], or None."""
    tot, cor = collections.Counter(), collections.Counter()
    for l in lines:
        if not l.strip():
            continue
        try:
            d = json.loads(l)
        except Exception:
            continue
        s = d.get("sample")
        if s is None:
            continue
        tot[s] += 1
        if d.get("answer_correct"):
            cor[s] += 1
    if not tot:
        return None
    return [100.0 * cor[s] / tot[s] for s in sorted(tot)]


def get_persample(student, teacher, priv, method, ds):
    cache = f"/tmp/persample_{cellname(student, teacher, priv, method)}_{ds}.json"
    if os.path.exists(cache):
        try:
            v = json.load(open(cache))
            if v:
                return v
        except Exception:
            pass
    fn = f"eval_iclr_{priv}_{method}_{teacher}_{ds}.jsonl"
    local = f"{LOCAL_DIR}/{fn}"
    if os.path.exists(local):
        ps = _persample(open(local))
    else:
        key = f"{REG}/checkpoint/{cellname(student, teacher, priv, method)}/soft/seed1/eval_rollouts/{fn}"
        p = subprocess.Popen(["aws", "s3", "cp", key, "-", "--region", REGION, "--only-show-errors"],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        ps = _persample(p.stdout)
        p.wait()
    if ps:
        json.dump(ps, open(cache, "w"))
    return ps


def cell_str(ps):
    if not ps:
        return f"{'--':>13}"
    m = statistics.mean(ps)
    s = statistics.stdev(ps) if len(ps) > 1 else 0.0
    return f"{m:.1f}±{s:.1f}".rjust(13)


def render(student, teachers):
    data = {}
    for t in teachers:
        for p in PRIVS:
            for mk, _ in METHODS:
                for dk, _ in DATASETS:
                    data[(t, p, mk, dk)] = get_persample(student, t, p, mk, dk)
    for t in teachers:
        for dk, dlabel in DATASETS:
            n = next((len(data[(t, p, mk, dk)]) for p in PRIVS for mk, _ in METHODS
                      if data[(t, p, mk, dk)]), 0)
            ntxt = f"{n} samples" if n else "no data yet"
            print(f"\n=== {dlabel}  mean±σ over {ntxt}  (student={student}, teacher={t})  "
                  f"rows=privilege  cols=algorithm ===")
            print(f"{'privilege':<10}" + "".join(f"{disp:>13}" for _, disp in METHODS))
            for p in PRIVS:
                print(f"{p:<10}" + "".join(cell_str(data[(t, p, mk, dk)]) for mk, _ in METHODS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", default="1.7b")
    ap.add_argument("--teachers", nargs="+", default=["1.7b", "4b", "8b"])
    a = ap.parse_args()
    render(a.student, a.teachers)
    print("\nσ = sample std (ddof=1) across the 8 samples/problem at T=0.7 (single seed).")
    print("middle column = ladder/DPS (per our discussion, NOT relabeled 'dail').")


if __name__ == "__main__":
    main()
