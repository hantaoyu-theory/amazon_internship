import json
lf=json.load(open("results/judge_local/faithful_local.json"))
def F(*keys):
    for k in keys:
        if k in lf: return lf[k]["faithful_pct"]
    return None
M={
 ("base","1.7b"):["FF_base_1.7b"],("base","4b"):["CAL_base_4b"],("base","8b"):["base_8b"],("base","14b"):["FF_base_14b"],("base","32b"):["FF_base_32b"],
 ("vocab","1.7b"):["FF_vocab_1.7b"],("vocab","4b"):["FF_vocab_4b"],("vocab","8b"):["vocab_8b"],("vocab","14b"):["FF_vocab_14b"],
 ("skeleton","1.7b"):["FF_skeleton_1.7b"],("skeleton","4b"):["skel_4b"],("skeleton","8b"):["skel_8b"],("skeleton","14b"):["FF_skeleton_14b"],("skeleton","32b"):["FF_skeleton_32b"],
 ("gold","1.7b"):["FF_gold_1.7b"],("gold","4b"):["CAL_gold_4b"],("gold","8b"):["gold_8b"],("gold","14b"):["FF_gold_14b"],("gold","32b"):["FF_gold_32b"],
 ("ladder","1.7b"):["ladderR_1.7b"],("ladder","4b"):["ladderR_4b"],("ladder","8b"):["ladderR_8b"],("ladder","14b"):["FF_ladder_14b"],("ladder","32b"):["FF_ladder_32b"],
 ("frontier","1.7b"):["FF_frontier_1.7b"],("frontier","4b"):["t1_4b"],("frontier","8b"):["t1_8b"],("frontier","14b"):["FF_frontier_14b"],("frontier","32b"):["FF_frontier_32b"],
}
def cell(p,s): return F(*M.get((p,s),[]))
S=["1.7b","4b","8b","14b","32b"]
rows=[("base","base"),("OPSD(vocab)","vocab"),("OPSD(skeleton)","skeleton"),("OPSD(gold)","gold"),("OPSD(ladder)","ladder"),("OPSD(frontier)","frontier")]
data={lab:[cell(k,s) for s in S] for lab,k in rows}
colmax=[]
for i in range(5):
    vals=[data[lab][i] for lab,_ in rows if data[lab][i] is not None]
    colmax.append(max(vals) if vals else None)
print("FAITHFULNESS (local Qwen-32B judge, faithful%); * = column max")
print(f"{'method':16s}"+"".join(f"{s:>8s}" for s in S))
for lab,_ in rows:
    out=""
    for i,v in enumerate(data[lab]):
        if v is None: out+=f"{'-':>8s}"
        elif v==colmax[i]: out+=f"{'*'+str(v)+'*':>8s}"
        else: out+=f"{v:>8}"
    print(f"{lab:16s}{out}")
