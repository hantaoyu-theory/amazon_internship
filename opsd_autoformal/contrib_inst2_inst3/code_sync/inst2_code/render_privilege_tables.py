#!/usr/bin/env python3
"""Render the ICLR tables in the FIXED-(student, teacher) orientation.

One table per (student, teacher):
    ROWS    = privilege the teacher receives  {base, vocab, gold}   (weak -> strong)
    COLUMNS = algorithm                        {sft, dail, opd}
where `dail` is the method named `ladder` internally (DPS / DAIL Direct Sampling).

Each cell reads metrics.{z3_acc, pw_acc, folio_acc, pass4} from that cell's stats.json,
preferring this run's local /tmp copy, else pulling READ-ONLY from the S3 registry
(cached to /tmp so we touch S3 at most once per cell). This is a local reporting
helper only -- it never writes to S3.

Usage:
    python render_privilege_tables.py                       # student 1.7b, teachers 1.7b 4b 8b, all metrics
    python render_privilege_tables.py --teachers 4b         # one teacher
    python render_privilege_tables.py --metric z3           # one metric across teachers
    python render_privilege_tables.py --student 4b --teachers 4b 8b 14b 32b
"""
import argparse, json, os, subprocess

REG = "s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_proverqa_newprompt"
REGION = "eu-south-1"
PRIVS = ["base", "vocab", "gold"]                                  # rows: weak -> strong privilege
METHODS = [("sft", "sft"), ("ladder", "dail"), ("opd", "opd")]     # (internal key, column label)
METRICS = [("z3_acc", "z3"), ("pw_acc", "ProofWriter"),
           ("folio_acc", "FOLIO"), ("pass4", "pass^4")]


def cellname(student, teacher, priv, method):
    return f"qwen3_{student}_seeing_{teacher}_{priv}_{method}"


def _ready(s):
    """A finished cell has a real metrics block with a z3 number.

    Unfinished cells carry a 3-byte placeholder stats.json ('{}') written at grid-init
    time, so `metrics` is absent until the owning instance overwrites it on completion.
    """
    return bool(s) and isinstance(s.get("metrics"), dict) and s["metrics"].get("z3_acc") is not None


def _read(path):
    try:
        return json.load(open(path))
    except Exception:
        return None


def load_stats(student, teacher, priv, method):
    """Return the cell's finished stats dict, or None if it isn't finished/present.

    Only a *finished* cell is ever cached; a placeholder is never cached (and any stale
    placeholder cache is dropped) so that a cell finishing on another instance is picked
    up on the next render rather than masked forever by a poisoned cache.
    """
    # this run writes vocab stats to /tmp; prefer them (always current, no S3 hit)
    local = f"/tmp/stats_iclr_{priv}_{method}_{teacher}.json"
    if student == "1.7b" and os.path.exists(local):
        s = _read(local)
        if _ready(s):
            return s
    cache = f"/tmp/stats_pull_{cellname(student, teacher, priv, method)}.json"
    if os.path.exists(cache):
        s = _read(cache)
        if _ready(s):
            return s
        os.remove(cache)  # stale placeholder / corrupt — drop it and re-pull below
    key = f"{REG}/checkpoint/{cellname(student, teacher, priv, method)}/soft/seed1/stats.json"
    r = subprocess.run(["aws", "s3", "cp", key, cache, "--region", REGION, "--only-show-errors"],
                       capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(cache):
        return None
    s = _read(cache)
    if _ready(s):
        return s
    try:                       # don't keep a poisoned (placeholder/empty) cache
        os.remove(cache)
    except OSError:
        pass
    return None


def fmt(v):
    return f"{v:>10}" if v is not None else f"{'--':>10}"


def render(student, teachers, metric_filter):
    metrics = [m for m in METRICS if (metric_filter is None or metric_filter.lower() in m[1].lower())]
    data = {}   # (teacher, priv, method_key) -> metrics dict or None
    for t in teachers:
        for p in PRIVS:
            for mk, _ in METHODS:
                s = load_stats(student, t, p, mk)
                data[(t, p, mk)] = (s.get("metrics") if s else None)
    for t in teachers:
        for mkey, mlabel in metrics:
            print(f"\n=== {mlabel}   (student={student}, teacher={t})   rows=privilege  cols=algorithm ===")
            print(f"{'privilege':<10}" + "".join(f"{disp:>10}" for _, disp in METHODS))
            for p in PRIVS:
                cells = [fmt((data[(t, p, mk)] or {}).get(mkey) if data[(t, p, mk)] else None)
                         for mk, _ in METHODS]
                print(f"{p:<10}" + "".join(cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", default="1.7b")
    ap.add_argument("--teachers", nargs="+", default=["1.7b", "4b", "8b"])
    ap.add_argument("--metric", help="restrict to metrics whose label contains this (e.g. z3)")
    a = ap.parse_args()
    render(a.student, a.teachers, a.metric)


if __name__ == "__main__":
    main()
