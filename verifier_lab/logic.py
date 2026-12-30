"""Positive forward chaining over signed atoms, as in ProofWriter OWA. Explicit negation only."""
import re,random
from functools import lru_cache
A=r'!?[a-z][a-z_0-9]*\([a-z][a-z_0-9]*(?:,[a-z][a-z_0-9]*)?\)'
def flip(a):return a[1:] if a.startswith('!') else '!'+a
def norm(a):
 a=re.sub(r'\s+','',a).lower().replace('¬','!').replace('~','!')
 if not re.fullmatch(A,a):raise ValueError(a)
 return a
def args(a):return a.split('(')[1][:-1].split(',')
def bind(a,c):return re.sub(r'(?<=[(,])x(?=[,)])',c,a)
def clause(s):
 s=re.sub(r'^\s*\d+\s*[.):]\s*','',s.strip().rstrip('.')).replace('→','->').replace('∧','&')
 p=s.split('->')
 if len(p)>2:raise ValueError(s)
 b=tuple(sorted(set(norm(x) for x in p[0].split('&')))) if len(p)==2 else ()
 h=norm(p[-1])
 if ('x' in args(h) and not any('x' in args(a) for a in b)) or len(b)>6:raise ValueError(s)
 return b,h
def render(c):return (' & '.join(c[0])+' -> ' if c[0] else '')+c[1]
def parse(text):
 lines=[s.strip() for s in text.strip().splitlines() if s.strip() and not s.strip().startswith('```')]
 if len(lines)<2 or not lines[-1].startswith('?') or len(lines)>80:raise ValueError('lines')
 q=norm(lines[-1][1:])
 if 'x' in args(q):raise ValueError('query')
 rules=[clause(s) for s in lines[:-1]]
 arity={}
 for b,h in rules+[((),q)]:
  for a in (*b,h):
   p=a.lstrip('!').split('(')[0]
   if arity.setdefault(p,len(args(a)))!=len(args(a)):raise ValueError('arity')
 return rules,q
def ground(rules,extra=()):
 domain={t for b,h in rules for a in (*b,h) for t in args(a) if t!='x'}|set(extra)
 if len(domain)>48:raise ValueError('domain')
 return [(i,frozenset(bind(a,c) for a in b),bind(h,c)) for i,(b,h) in enumerate(rules) for c in (sorted(domain) if any('x' in args(a) for a in b) else ['x'])]
def solve(gr,drop=(),facts=()):
 known=set(facts)
 while True:
  new={h for i,b,h in gr if i not in drop and b<=known}
  if new<=known:break
  known.update(new)
 if any(flip(x) in known for x in known):return None
 return known
def ask(k,q):
 if k is None:return 'Invalid'
 return 'True' if q in k else 'False' if flip(q) in k else 'Unknown'
def prompt(ex):
 sys='''Translate the premises and query into executable rules. Output only one line per premise in order, then a final line beginning with ? for the query. No numbering, markdown or explanation. Use lowercase, underscore for spaces, drop articles, use singular nouns and third-person singular verbs. Use x for a variable and ! for explicit negation. Do not infer new facts or answer the query.
Examples:
The bald eagle is green. => green(bald_eagle)
Anne does not like the bear. => !likes(anne,bear)
All blue, cold people are rough. => blue(x) & cold(x) -> rough(x)
If something chases the cat and it is big then it is not nice. => chases(x,cat) & big(x) -> !nice(x)
If Bob is red then Bob is smart. => red(bob) -> smart(bob)
Query: The cat is not rough. => ? !rough(cat)'''
 if ex.get('nl'):sys=sys.replace('one line per premise in order','one line per atomic fact or rule, splitting compound sentences')
 return [{'role':'system','content':sys},{'role':'user','content':'Premises:\n'+'\n'.join(ex['text'])+'\nQuery: '+ex['query']}]
def target(e):return '\n'.join(e['gold'])+'\n? '+e['q']
