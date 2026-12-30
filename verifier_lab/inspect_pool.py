from logic import *
import json,collections,sys
rows={e['id']:e for e in json.load(open('data/'+sys.argv[1]+'.json'))}
counts=collections.Counter();errs=[]
for l in open(sys.argv[2]):
 r=json.loads(l);e=rows[r['id']];counts['rows']+=1
 try:
  rules,q=parse(r['text']);k=solve(ground(rules))
 except ValueError as err:counts['parse '+str(err)[:10]]+=1;continue
 counts['valid']+=int(k is not None);counts['correct']+=int(ask(k,q)==e['y']);counts['exact']+=int(set(rules)==set(map(clause,e['gold'])) and q==e['q']);counts['aligned']+=int(len(rules)==len(e['gold']))
 for c,t,s in zip(rules,e['gold'],e['text']):
  if c!=clause(t):errs.append((s,t,render(c)))
print(counts.most_common(15));print(*errs[:6],sep='\n')
