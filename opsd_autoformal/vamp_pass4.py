"""Vampire-verdict pass^4 (and mean acc) per cell. Re-scores each rollout row's frozen FOL with Vampire,
groups by problem (8 consecutive samples), and computes unbiased pass^4 = mean_i C(c_i,4)/C(8,4) where
c_i = # Vampire-correct of the 8 samples. Input: {tag: rollout_path} JSON. Output: results/<out>.json."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from math import comb
sys.path.insert(0, "core")
from verify import extract_fol
from fol_to_tptp import verdict_e

def one(row):
    g = str(row.get("gold_answer")); prem, concl = extract_fol(row.get("full_text", ""))
    if concl is None: return 0
    try:
        v, _ = verdict_e(prem, concl, timeout=3); return int(str(v) == g)
    except Exception:
        return 0

if __name__ == "__main__":
    cells = json.load(open(sys.argv[1]))
    outname = sys.argv[2] if len(sys.argv) > 2 else "vamp_pass4"
    S = 8; out = {}
    for tag, fn in cells.items():
        rows = [json.loads(l) for l in open(fn) if l.strip()]
        assert len(rows) % S == 0, f"{tag}: {len(rows)} rows not divisible by {S}"
        with ProcessPoolExecutor(max_workers=160) as ex:
            vc = list(ex.map(one, rows, chunksize=4))
        n = len(rows) // S
        acc = round(100 * sum(vc) / len(rows), 1)
        p4 = round(100 * sum(comb(sum(vc[i*S:(i+1)*S]), 4) / comb(S, 4) for i in range(n)) / n, 1)
        out[tag] = {"vamp_acc": acc, "vamp_pass4": p4, "n": n}
        print(f"{tag:22s} vamp_acc={acc:5} vamp_pass4={p4:5} (n={n})", flush=True)
    json.dump(out, open(f"results/{outname}.json", "w"), indent=1)
    print("DONE")
