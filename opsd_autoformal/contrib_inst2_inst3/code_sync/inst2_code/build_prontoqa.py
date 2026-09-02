"""Build data/prontoqa_val.json in our eval format {id,difficulty,ctx,q,gold_answer}.
ProntoQA (renma/ProntoQA, split=validation, n=500): 2-way True/False over synthetic
ontology chains. context=premises, question="Is the following statement true or false? <S>",
options=['A) True','B) False'], answer in {A,B}. We map A->True, B->False (gold_answer in our
3-way {True,False,Unknown} space — ProntoQA never uses Unknown). q = the bare statement S.
"""
import json, re, datasets

d = datasets.load_dataset('renma/ProntoQA', split='validation')
out = []
for ex in d:
    opts = {o.split(')')[0].strip(): o.split(')',1)[1].strip() for o in ex['options']}  # {'A':'True','B':'False'}
    gold = opts.get(ex['answer'].strip())
    if gold not in ('True', 'False'):
        continue
    # strip the "Is the following statement true or false?" wrapper -> bare statement
    q = re.sub(r'^\s*Is the following statement true or false\?\s*', '', ex['question']).strip()
    out.append({
        "id": ex['id'],
        "difficulty": "prontoqa",          # single bucket; no difficulty labels in source
        "ctx": ex['context'].strip(),
        "q": q,
        "gold_answer": gold,
    })
json.dump(out, open('data/prontoqa_val.json', 'w'), indent=0)
from collections import Counter
print(f"wrote data/prontoqa_val.json  n={len(out)}  gold dist={dict(Counter(r['gold_answer'] for r in out))}")
print("sample:", json.dumps(out[0], indent=1)[:400])
