"""Compute the registry's canonical trace stats.json for a generated traj.jsonl.

Fields match the existing registry leaves (traces/model_quality/*/stats.json) so the new BARE/8192
traces are directly comparable to the ones already there:
  n, answer_correct_pct, answer_correct, truncated_pct, no_fol_block_pct, max_new, prompt, split

  truncated      = the completion hit the --max-new cap (tokenized length >= max_new)
  no_fol_block   = no parsable ```fol``` block (extract_fol returns no conclusion)

Usage: python trace_stats.py --traj results/x.jsonl --model Qwen/Qwen3-4B --max-new 8192 [--out s.json]
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "core"))
from verify import extract_fol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True)
    ap.add_argument("--model", required=True, help="tokenizer used to measure truncation")
    ap.add_argument("--max-new", type=int, default=8192)
    ap.add_argument("--split", default="train_1200")
    ap.add_argument("--prompt", default="BARE")
    ap.add_argument("--out", default=None, help="write here (default: stdout)")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.traj) if l.strip()]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    n = len(rows)
    ok = sum(1 for r in rows if r.get("answer_correct"))
    trunc = nofol = 0
    for r in rows:
        t = r.get("full_text", "")
        if len(tok(t, add_special_tokens=False)["input_ids"]) >= a.max_new:
            trunc += 1
        _, concl = extract_fol(t)
        if concl is None:
            nofol += 1
    st = {"n": n,
          "answer_correct_pct": round(100 * ok / n, 1) if n else None,
          "answer_correct": ok,
          "truncated_pct": round(100 * trunc / n, 1) if n else None,
          "no_fol_block_pct": round(100 * nofol / n, 1) if n else None,
          "max_new": a.max_new, "prompt": a.prompt, "split": a.split}
    out = json.dumps(st, indent=1)
    if a.out:
        open(a.out, "w").write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
