"""Recompute observations 2 and 3 from saved target text and raw greedy generations."""
import csv,json,statistics,math
from pathlib import Path
from score import evaluate,truth
from logic import target
def read(f):return json.loads(Path(f).read_text())
def by_id(path):return {e['id']:e for e in read(f'data/{path}.json')}
train=by_id('nltrain'); nl=by_id('natlang');pw=by_id('test')
gold={k:truth(e) for k,e in train.items()}
plan=read('plan.json')
def raw(name,split,ref,n):
    p=Path(f'runs/{name}.{split}.jsonl')
    rows=[json.loads(line) for line in p.open()]
    assert {r['id'] for r in rows}==set(list(ref)[:n]) and len(rows)==n
    vals=[evaluate(ref[r['id']],r['text'])[0] for r in rows]
    out=[sum(v['correct'] for v in vals), statistics.mean(v.get('rule_f1',0) for v in vals)]
    saved=read(p.with_suffix('.metrics.json'))['mean']
    assert math.isclose(saved['correct'],out[0]/n) and math.isclose(saved.get('rule_f1',0),out[1])
    return out
results=[]
common=None
for a in ['verdict','uniform4','active4','full','anchor']:
    block=[]
    for seed in (plan['seeds'] if a!='anchor' else ['shared']):
        name=f'{a}_s{seed}' if a!='anchor' else 'anchor'
        f1=None
        if a!='anchor':
            folder=Path(f'runs/select{seed}')
            targets=read(folder/f'{a}.json')
            if common is None:common={v['id'] for v in targets}
            assert {v['id'] for v in targets}==common and len(common)==len(targets)==1284
            if a=='full':assert all(v['text']==target(train[v['id']]) for v in targets)
            f1=statistics.mean(evaluate(train[v['id']],v['text'],gold[v['id']])[0]['rule_f1'] for v in targets)
            if a!='full':assert math.isclose(f1,read(folder/'summary.json')['arms'][a]['rule_f1'])
        n,r=raw(name,'natlang',nl,482);m,_=raw(name,'test',pw,300)
        block.append([a,seed,100*f1 if f1 is not None else '',100*r,n,100*n/482,m,100*m/300])
        print(block[-1],flush=True)
    results.extend(block)
    print('mean',a,[statistics.mean(x[i] for x in block) if block[0][i]!='' else None for i in (2,3,5,7)])
with open('paper/observations_2_3.csv','w') as f:
    w=csv.writer(f);w.writerow(['arm','seed','selected_target_rule_F1_pct','natlang_test_rule_F1_pct','natlang_correct_of_482','natlang_accuracy_pct','pw_depth5_correct_of_300','pw_depth5_accuracy_pct']);w.writerows(results)
