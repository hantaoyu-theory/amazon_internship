## CHEATING per privilege = z3-accuracy - faithfulness (higher gap = more verifier-gaming).
## faithfulness on the LOCAL Qwen-32B judge scale (calibrated: base_4b=50.0, gold_4b=59.7).
local_faith={"base_4b":50.0,"gold_4b":59.7,"skel_4b":57.0,"t1_4b":59.0,"ladder_4b":62.7,
             "gold_8b":None,"skel_8b":62.7,"ladder_8b":61.0,"t1_8b":None,"selfR_8b":63.0}
z3={"base_4b":61.0,"gold_4b":80.7,"skel_4b":76.0,"t1_4b":79.0,"ladder_4b":85.0,
    "base_8b":66.7,"gold_8b":84.7,"skel_8b":80.7,"ladder_8b":84.0,"t1_8b":79.7,"selfR_8b":87.3}

print("=== CHEATING per privilege at 4B (z3 - local-faithful; higher = more gaming) ===")
print(f"{'privilege':22s}{'z3':>6s}{'faith':>7s}{'gap':>7s}")
order=[("base","base"),("skeleton","skel"),("ladder(+1)","ladder"),("frontier(235B)","t1"),("gold","gold")]
rows=[]
for lab,k in order:
    z=z3.get(f"{k}_4b"); f=local_faith.get(f"{k}_4b")
    if z is not None and f is not None:
        rows.append((lab,z,f,round(z-f,1)))
for lab,z,f,g in sorted(rows,key=lambda r:r[3]):   # sort by cheating, least first
    print(f"{lab:22s}{z:>6}{f:>7}{g:>7}")
