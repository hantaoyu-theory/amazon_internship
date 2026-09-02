#!/usr/bin/env python3
"""Merge sharded eval.py outputs into the single canonical tag.

Why: eval.py's OOD-transfer stage runs one process per dataset, so with 2 transfer sets only
2 of 8 GPUs work (measured: 4.5 h with 6 GPUs idle on a 7B student at 16384). With eval.py's
new --shard i/N, one dataset spreads over N GPUs; this script recombines the pieces.

Correctness: every field in eval.py's summary is a mean over problems or over (problem,sample)
pairs, so merging is a WEIGHTED AVERAGE by each shard's n_problems (n_samples is constant) —
which is exactly what the unsharded run computes. executable_rate is merged from the summaries
rather than the rollouts because eval.py does not write per-row `executable`.

  merge_eval_shards.py --dir results --tag iclr_x_pw --nshards 4
    reads  results/eval_<tag>_sh{0..N-1}.{json,jsonl}
    writes results/eval_<tag>.{json,jsonl}   (the name build_iclr_stats.py expects)
"""
import argparse, json, os, glob

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="results")
ap.add_argument("--tag", required=True)
ap.add_argument("--nshards", type=int, required=True)
a = ap.parse_args()

parts = []
for i in range(a.nshards):
    p = f"{a.dir}/eval_{a.tag}_sh{i}.json"
    if not os.path.exists(p):
        raise SystemExit(f"MERGE FAIL: missing shard summary {p}")
    parts.append(json.load(open(p)))

S = parts[0]["n_samples"]
for p in parts:
    if p["n_samples"] != S:
        raise SystemExit(f"MERGE FAIL: n_samples differs across shards ({p['n_samples']} vs {S})")

N = sum(p["n_problems"] for p in parts)
w = lambda key: sum(p[key] * p["n_problems"] for p in parts) / N          # weight by problems
wopt = lambda key: (sum(p[key] * p["n_problems"] for p in parts) / N
                    if all(p.get(key) is not None for p in parts) else None)

# per_sample_acc is a per-index list -> weighted elementwise
psa = [sum(p["per_sample_acc"][s] * p["n_problems"] for p in parts) / N for s in range(S)]

comm_n = sum(p["committal_n"] for p in parts)
comm_acc = (sum(p["committal_acc"] * p["committal_n"] for p in parts if p["committal_acc"] is not None)
            / comm_n) if comm_n else None

bd = {}
for p in parts:
    for d, v in p["by_difficulty"].items():
        e = bd.setdefault(d, {"n": 0, "corr": 0.0})
        e["n"] += v["n"]; e["corr"] += v["acc"] * v["n"]
by_diff = {d: {"n": e["n"], "acc": e["corr"] / e["n"]} for d, e in bd.items()}

merged = dict(parts[0])
merged.update({
    "tag": a.tag, "n_problems": N,
    "answer_correct_mean": w("answer_correct_mean"),
    "executable_rate": w("executable_rate"),
    "per_sample_acc": psa,
    "pass4": wopt("pass4"),
    "pass4_first4": wopt("pass4_first4"),
    "committal_n": comm_n, "committal_acc": comm_acc,
    "by_difficulty": by_diff,
    "merged_from_shards": a.nshards,
})
json.dump(merged, open(f"{a.dir}/eval_{a.tag}.json", "w"), indent=2)

with open(f"{a.dir}/eval_{a.tag}.jsonl", "w") as out:
    for i in range(a.nshards):
        f = f"{a.dir}/eval_{a.tag}_sh{i}.jsonl"
        if os.path.exists(f):
            out.write(open(f).read())

print(f"merged {a.nshards} shards -> eval_{a.tag}.json  "
      f"(n={N}, acc={merged['answer_correct_mean']:.4f}, pass4={merged['pass4']})")
