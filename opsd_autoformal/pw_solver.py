"""Minimal ProofWriter forward-chaining solver (closed-world, Horn rules). Parses facts + 'If...then...'
rules from the ctx, forward-chains to fixpoint, answers a query atom True/False/Unknown (CWA:
derivable->True, negation-derivable->False, else Unknown). Used to recompute answers for counterfactuals."""
import re
def parse_atom(s):
    s=s.strip().strip('.').lower()
    neg = ' not ' in s or "n't" in s or s.startswith('not ')
    s2=s.replace(' does not ',' ').replace(' do not ',' ').replace(' not ',' ').replace("n't",'')
    # normalize "the X is Y" / "the X verbs the Z"
    s2=re.sub(r'\bthe\b',' ',s2); s2=re.sub(r'\bsomething\b','SOMETHING',s2)
    toks=s2.split()
    return (neg, tuple(toks))
def parse_ctx(ctx):
    sents=[x.strip() for x in re.split(r'(?<=[a-z])\.\s',ctx) if x.strip()]
    facts=set(); negfacts=set(); rules=[]
    for s in sents:
        sl=s.strip().strip('.').lower()
        if sl.startswith('if'):
            m=re.match(r'if (.+?) then (.+)', sl)
            if not m: continue
            cond=m.group(1); concl=m.group(2)
            conds=[parse_atom(c) for c in re.split(r'\band\b',cond)]
            rules.append((conds,parse_atom(concl)))
        else:
            neg,a=parse_atom(s)
            (negfacts if neg else facts).add(a)
    return facts,negfacts,rules
def fixpoint(facts,negfacts,rules,max_iter=50):
    F=set(facts); NF=set(negfacts)
    for _ in range(max_iter):
        new=False
        for conds,(cneg,catom) in rules:
            ok=True
            for (nneg,natom) in conds:
                # 'something' rules: substitute — handled crudely by matching any subject
                target = NF if nneg else F
                if natom not in target:
                    # try SOMETHING-generalization: rule with SOMETHING matches any entity that has the property
                    ok=False; break
            if ok:
                tgt=NF if cneg else F
                if catom not in tgt: tgt.add(catom); new=True
        if not new: break
    return F,NF
def answer(ctx,query):
    facts,negfacts,rules=parse_ctx(ctx)
    F,NF=fixpoint(facts,negfacts,rules)
    qneg,qatom=parse_atom(query)
    pos = qatom in F; neg = qatom in NF
    if qneg: pos,neg=neg,pos
    if pos and not neg: return "True"
    if neg and not pos: return "False"
    return "Unknown"

if __name__=="__main__":
    import json
    d=json.load(open("data/proofwriter_val.json"))
    correct=0; n=0
    for r in d[:50]:
        q=r["q"].split("statement")[-1].split("?")[0].replace("true, false, or unknown","").strip().strip(":").strip()
        # query is after the ? in q usually: "... : The dog is red." -> take the trailing sentence
        m=re.search(r'\?\s*(.+)', r["q"]); query = m.group(1) if m else r["q"]
        pred=answer(r["ctx"], query); n+=1; correct+=(pred==r["gold_answer"])
    print(f"forward-chainer vs gold on 50 ProofWriter: {correct}/{n} = {round(100*correct/n)}% (need high to trust it)")
