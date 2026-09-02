"""Merge eval.py --shard outputs into the SAME artifacts an unsharded eval.py run would write:
  results/eval_<tag>.jsonl   (all rollouts, shard0..shardN-1 concatenated in order)
  results/eval_<tag>.json    (summary; identical schema + values to eval.py's summary)

The per-row 'answer_correct' is already the (z3) verdict eval.py wrote, so NO re-scoring happens here —
this is a pure aggregation. Problem grouping is by CONSECUTIVE n_samples rows (eval.py writes a problem's
S samples together; concatenating shards preserves that), NOT by id (ProverQA id is not unique).

  python merge_eval_shards.py --tag iclr_..._pw --shards 8 --n-samples 8 [--dir results]
"""
import argparse, glob, json, os
from math import comb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--shards", type=int, required=True)
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--dir", default="results")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--max-new", type=int, default=None)
    args = ap.parse_args()
    S = args.n_samples

    rows = []
    for i in range(args.shards):
        fn = f"{args.dir}/eval_{args.tag}.shard{i}.jsonl"
        if not os.path.exists(fn):
            raise SystemExit(f"MISSING shard {fn} — cannot merge (some shard eval failed)")
        rows.extend(json.loads(l) for l in open(fn) if l.strip())

    merged = f"{args.dir}/eval_{args.tag}.jsonl"
    with open(merged, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    N = len(rows)
    assert N % S == 0, f"{N} rows not divisible by n_samples={S} (a shard eval is incomplete)"
    n = N // S
    correct = sum(r["answer_correct"] for r in rows)
    per_sample = [0] * S
    per_item = []
    first4 = []
    comm_tot = comm_corr = 0
    by_n = {}
    by_c = {}
    for p in range(n):
        chunk = rows[p * S:(p + 1) * S]            # a single problem's S samples, in order
        oks = [int(r["answer_correct"]) for r in chunk]
        for si, ok in enumerate(oks):
            per_sample[si] += ok
        c_i = sum(oks); per_item.append(c_i)
        first4.append(int(all(oks[:4])) if S >= 4 else 0)
        d = chunk[0].get("difficulty")
        by_n[d] = by_n.get(d, 0) + S; by_c[d] = by_c.get(d, 0) + c_i
        if chunk[0].get("gold_answer") != "Unknown":
            comm_tot += S; comm_corr += c_i

    pass4 = (sum(comb(c, 4) for c in per_item) / (n * comb(S, 4))) if S >= 4 else None
    summary = {"tag": args.tag, "model": None, "adapter": None, "data": None,
               "n_problems": n, "n_samples": S, "temperature": args.temperature, "max_new": args.max_new,
               "answer_correct_mean": correct / N, "executable_rate": None,   # 'executable' not in rollout rows
               "per_sample_acc": [c / n for c in per_sample],
               "pass4": pass4, "pass4_note": "unbiased C(c,4)/C(n_samples,4); merged from shards",
               "pass4_first4": (sum(first4) / len(first4) if S >= 4 else None),
               "committal_n": comm_tot, "committal_acc": (comm_corr / comm_tot if comm_tot else None),
               "by_difficulty": {d: {"n": by_n[d], "acc": by_c[d] / by_n[d]} for d in by_n}}
    json.dump(summary, open(f"{args.dir}/eval_{args.tag}.json", "w"), indent=2)
    # tidy: drop the shard files now that the merged pair exists
    for i in range(args.shards):
        try: os.remove(f"{args.dir}/eval_{args.tag}.shard{i}.jsonl")
        except OSError: pass
    print(f"[merge] {args.tag}: {n} problems x {S} -> acc={100*correct/N:.1f}% "
          f"pass4={100*pass4:.1f}% ({N} rows) -> {merged}")


if __name__ == "__main__":
    main()
