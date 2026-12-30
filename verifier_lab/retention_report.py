import datetime,subprocess,json
from pathlib import Path
from summarize import get,pair,col,write,seeds,titles,np
order=['full','repeatnl','retention','verdict','active4']
titles.update(retention='Format replay',repeatnl='NatLang repetition')
lines=['# Exploratory retention experiment','',str(datetime.datetime.now().astimezone()),'','See replay_protocol.md. A row appears after evaluation is complete for at least one seed. The first NatLang scores were used to design this follow-up. The 635 extra templated cases were held out of the earlier comparison.','','|Training|Seeds|NatLang accuracy|NatLang rule F1|Relation accuracy|Relation valid|Attribute accuracy|Attribute valid|','|---|---:|---:|---:|---:|---:|---:|---:|']
groups={};output={}
for a in order:
 pairs=[(get(a,s,'pwextra'),get(a,s,'natlang')) for s in seeds]
 pairs=[(x,y) for x,y in pairs if x and y]
 if not pairs:continue
 def subset(prefix):return [{k:v for k,v in x.items() if k.startswith(prefix)} for x,y in pairs]
 rel=subset('Rel');att=subset('Att')
 assert all(len(x)==293 for x in rel) and all(len(x)==342 for x in att)
 groups[a]=rel
 nl=[y for x,y in pairs]
 vals=[np.mean([col(x,k).mean() for x in d]) for d,k in [(nl,'correct'),(nl,'rule_f1'),(rel,'correct'),(rel,'valid'),(att,'correct'),(att,'valid')]]
 output[a]=vals
 lines.append('|'+titles[a]+'|'+str(len(rel))+'|'+'|'.join(f'{v:.1f}' for v in vals)+'|')
if all(len(groups.get(a,[]))==3 for a in order):
 r=pair(groups['retention'],groups['repeatnl'],'correct')
 lines+=['',f"Format replay minus NatLang repetition on relations is {r['mean']:+.2f} points. The paired 95% interval is [{r['lo']:+.2f}, {r['hi']:+.2f}]. Seed differences are "+', '.join(f'{v:+.2f}' for v in r['deltas'])+'.']
 rows=[' & '.join([titles[a]]+[f'{v:.1f}' for v in output[a]])+r' \\' for a in order]
 tex=[r'\paragraph{Replay control.} After observing the initial transfer results, we set aside the remaining 635 templated cases for a follow-up. We replaced 48 of the 1,284 gold training rows with the 48 templated examples used in the shared format warm-up. The repetition control replaced the same rows with other NatLang gold examples drawn from the remaining training set. This keeps the update count fixed. NatLang evaluation reuses the earlier test split.',r'\begin{table}[!ht]\centering\small\begin{tabular}{lrrrrrr}\toprule Training & NatLang & Rule F1 & Rel. acc. & Rel. valid & Attr. acc. & Attr. valid \\ \midrule',*rows,r'\bottomrule\end{tabular}\caption{Exploratory results averaged over three seeds. The second column is NatLang accuracy. The extra ProofWriter split contains 293 relational and 342 attribute cases.}\end{table}',r'The relational accuracy difference between format replay and NatLang repetition was $%+.2f$ points (paired 95\%% interval $[%+.2f,%+.2f]$). Replay changes both language and predicate coverage, so the contrast cannot isolate their separate effects.'%(r['mean'],r['lo'],r['hi'])]
 write('paper/revision/replay.tex','\n'.join(tex))
write('RETENTION.md','\n'.join(lines)+'\n')
if all(len(groups.get(a,[]))==3 for a in order):subprocess.run(['python','build_paper.py'],check=True)
