"""Vampire accuracy of an eval rollout jsonl, aggregated to MATCH eval.py's z3 answer_correct_mean:
per-problem mean sample-correctness, then mean over problems. Re-scores the frozen model FOL in
full_text with Vampire (verdict_e) instead of z3. Prints one float (mean acc %) to stdout.

  python vampire_acc.py <eval_rollout.jsonl>            # -> "42.7"
  python vampire_acc.py <jsonl> --json                  # -> {"vampire_mean": 42.7, "n_problems":203,...}
FOLIO gold FOL uses = and richer forms z3 parses poorly, so Vampire is the FOLIO scoring standard.
"""
import json, sys, os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "core"))
from verify import extract_fol
from fol_to_tptp import verdict_e


def _score(row):
    g = str(row.get("gold_answer"))
    prem, concl = extract_fol(row.get("full_text", ""))
    if concl is None:
        vp = "None"
    else:
        try:
            v, _ = verdict_e(prem, concl, timeout=3); vp = str(v)
        except Exception:
            vp = "None"
    return (str(row.get("id")), int(vp == g))


def vampire_mean(fn):
    rows = [json.loads(l) for l in open(fn) if l.strip()]
    with ProcessPoolExecutor(max_workers=min(180, os.cpu_count() or 8)) as ex:
        res = list(ex.map(_score, rows, chunksize=4))
    # per-problem mean over its samples, then mean over problems (== eval.py answer_correct_mean analogue)
    by = defaultdict(list)
    for pid, ok in res:
        by[pid].append(ok)
    per_prob = [sum(v) / len(v) for v in by.values()]
    mean = 100 * sum(per_prob) / len(per_prob) if per_prob else 0.0
    return dict(vampire_mean=round(mean, 1), n_problems=len(by), n_rows=len(rows))


if __name__ == "__main__":
    fn = sys.argv[1]
    d = vampire_mean(fn)
    if "--json" in sys.argv:
        print(json.dumps(d))
    else:
        print(d["vampire_mean"])
