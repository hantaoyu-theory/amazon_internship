"""
Build faithfulness-judge inputs from an eval jsonl, matching the 2026-06-23 uniform-rejudge standard:
- canonical extractor verify.extract_fol(full_text) -> (pred premises, pred conclusion)
- gold joined from data/proverqa_test.json BY INDEX (eval iterates the test set in order via zip;
  index-join is robust to the ProverQA id-nonuniqueness bug — never key on id)
- emits one item per problem: {idx, id, diff, ctx, q, gold_prem, gold_concl, pred_prem, pred_concl, no_fol}
  no_fol=True when the model emitted no parseable FOL block (judged 'no_fol', counts AGAINST faithful%).

Usage: python build_judge_inputs.py --eval results/eval_skel_4b_s300.jsonl --tag skel_4b --out results/judge_in_skel_4b.json
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "core"))
from verify import extract_fol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True, help="eval_<tag>.jsonl (rows with full_text, in test-set order)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--data", default="data/proverqa_test.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    gold = json.load(open(args.data))
    rows = [json.loads(l) for l in open(args.eval) if l.strip()]
    assert len(rows) == len(gold), f"eval n={len(rows)} != gold n={len(gold)} — index-join unsafe"

    items, n_nofol = [], 0
    for i, (r, g) in enumerate(zip(rows, gold)):
        # sanity: confirm the index-join lands on the same problem (id + gold_answer must agree)
        assert r["id"] == g["id"], f"row {i}: eval id {r['id']} != gold id {g['id']} (order mismatch)"
        pred_prem, pred_concl = extract_fol(r["full_text"])
        no_fol = pred_concl is None
        if no_fol:
            n_nofol += 1
        items.append({
            "idx": i, "id": g["id"], "diff": g["difficulty"], "ctx": g["ctx"], "q": g["q"],
            "gold_prem": g["gold_fol_premises"], "gold_concl": g["gold_fol_conclusion"],
            "pred_prem": pred_prem or [], "pred_concl": pred_concl or "", "no_fol": no_fol,
        })
    json.dump({"tag": args.tag, "items": items}, open(args.out, "w"))
    print(f"[judge-in] {args.tag}: {len(items)} items, {n_nofol} no_fol ({100*n_nofol/len(items):.1f}%) -> {args.out}")


if __name__ == "__main__":
    main()
