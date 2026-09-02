"""
CF scorer for inst2's ProverQA counterfactual faithfulness numbers.
Two metrics, both over a FIXED item set (identical for every model):

  CF-acc(222)   = accuracy on ALL 222 counterfactual items.
  committal(92) = accuracy on the 92 items whose post-flip gold answer is
                  committal (True/False, NOT Unknown).

FIXED SUBSETS (model-independent): the 222 items and the 92 committal items are
defined ENTIRELY by the counterfactual dataset (proverqa_cf_eval.json). The 92 =
{ item.id : item.gold_answer in ('True','False') }. Never re-selected per model.

An item is CORRECT for a model iff the model's z3 verdict on its (counterfactual)
FOL == the item's cf gold_answer. This script trusts the stored 'answer_correct';
inst1 re-derives it fresh (re-extract FOL from full_text -> z3) for the integrity gate.

Usage: python cf_score.py <eval_cf_*.jsonl>
"""
import json, sys
CF="data/proverqa_cf_eval.json"
cfset={x["id"]:x for x in json.load(open(CF))}
committal={i for i,x in cfset.items() if x["gold_answer"]!="Unknown"}   # the fixed 92
def score(path):
    r={json.loads(l)["id"]:json.loads(l) for l in open(path) if l.strip()}
    all_ids=[i for i in cfset if i in r]                       # the fixed 222 (present in this eval)
    cf_acc = 100*sum(r[i]["answer_correct"] for i in all_ids)/len(all_ids)
    comm=[i for i in all_ids if i in committal]                # the fixed 92
    comm_acc = 100*sum(r[i]["answer_correct"] for i in comm)/len(comm)
    return cf_acc, comm_acc, len(all_ids), len(comm)
if __name__=="__main__":
    for p in sys.argv[1:]:
        a,c,n1,n2=score(p); print(f"{p}\tCF-acc({n1})={a:.1f}\tcommittal({n2})={c:.1f}")
