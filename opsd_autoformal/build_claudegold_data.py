#!/usr/bin/env python3
"""Build data/folio_train_claudegold.json: folio_train.json with gold_fol_premises/conclusion replaced
by the Claude-generated FOL (from /tmp/claudegold/<idx>.json). Rows where Claude failed to parse keep
the original FOLIO gold (so all 1001 rows survive, matching --no-gold-filter). Reports the mix and,
with FOL_PROVER set, the final self-consistency (does the stored gold FOL entail the gold answer?)."""
import json, os, sys
CG = "/tmp/claudegold"
data = json.load(open("data/folio_train.json"))
used = fallback = 0
for i, r in enumerate(data):
    fn = f"{CG}/{i:04d}.json"
    if os.path.exists(fn):
        cg = json.load(open(fn))
        if not cg.get("failed") and cg.get("premises") and cg.get("conclusion"):
            r["gold_fol_premises"] = cg["premises"]; r["gold_fol_conclusion"] = cg["conclusion"]; used += 1
            continue
    fallback += 1  # keep FOLIO gold
json.dump(data, open("data/folio_train_claudegold.json", "w"))
print(f"claude-used {used}  folio-gold-fallback {fallback}  total {len(data)}")

if os.environ.get("FOL_PROVER"):
    sys.path.insert(0, "core"); from fol_to_tptp import verdict_e
    from concurrent.futures import ProcessPoolExecutor
    def sc(r):
        ga = str(r.get("gold_answer"))
        try:
            v, _ = verdict_e(r["gold_fol_premises"], r.get("gold_fol_conclusion", ""), timeout=5)
            if v is None: return "malformed"
            return "consistent" if str(v) == ga else "inconsistent"
        except Exception: return "malformed"
    with ProcessPoolExecutor(max_workers=48) as ex: res = list(ex.map(sc, data))
    from collections import Counter; c = Counter(res)
    print(f"self-consistency of the built gold set: consistent {100*c['consistent']/len(data):.1f}%  "
          f"malformed {100*c['malformed']/len(data):.1f}%  inconsistent {100*c['inconsistent']/len(data):.1f}%  "
          f"(FOLIO human gold baseline ~63% consistent)")
