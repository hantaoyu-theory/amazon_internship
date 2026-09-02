"""Vampire (FOL prover) accuracy for a cell's eval jsonl, appended to registry eval_scores.md.
Usage: python vampire_score.py <jsonl> <sz> <cellname>
  cellname = base | softsft_gold | softsft_skeleton | softsft_vocab  (maps to checkpoint/qwen3_<sz>_proverqa_<cellname>)
Scores each row's frozen FOL with Vampire (parallel), prints vamp-acc, appends '## vampire' section to the
cell's eval_scores.md in the registry (keeps existing fixed-z3 stats). Only appends if not already present."""
import json, sys, os, subprocess, re
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, "core")
os.environ.setdefault("FOL_PROVER", "/home/ubuntu/opsd_autoformal/bin/vampire")
from verify import extract_fol
from fol_to_tptp import verdict_e

jsonl, sz, cell = sys.argv[1], sys.argv[2], sys.argv[3]
# checkpoint folder name: base -> qwen3_<sz>_proverqa_base ; softsft_<priv> -> qwen3_<sz>_proverqa_softsft_<priv>
folder = f"qwen3_{sz}_proverqa_{cell}"
dst = f"s3://socrates-ml-pillar/hantaoyu/opsd_autoformal/registry/qwen3_proverqa/checkpoint/{folder}"

def one(row):
    g = str(row.get("gold_answer"))
    prem, concl = extract_fol(row.get("full_text", ""))
    if concl is None:
        vp = "None"
    else:
        try:
            v, _ = verdict_e(prem, concl, timeout=5.0); vp = str(v)
        except Exception:
            vp = "None"
    return (vp, g)

rows = [json.loads(l) for l in open(jsonl) if l.strip()]
n = len(rows)
with ProcessPoolExecutor(max_workers=64) as ex:
    res = list(ex.map(one, rows, chunksize=4))
vc = sum(vp == g for vp, g in res)
vacc = round(100*vc/n, 1)
print(f"VAMPIRE {folder}: {vacc}% (n={n}) from {os.path.basename(jsonl)}")

# fetch existing eval_scores.md, append a vampire section (idempotent)
cur = subprocess.run(["aws","s3","cp",f"{dst}/eval_scores.md","-","--region","eu-south-1"], capture_output=True, text=True).stdout
if "## vampire" in cur:
    # replace existing vampire section
    cur = re.sub(r"\n## vampire.*$", "", cur, flags=re.S)
vsec = f"\n## vampire\n- **vampire acc = {vacc}%** (n={n}, scorer: Vampire 4.9 FOL prover on frozen model FOL from {os.path.basename(jsonl)})\n"
open(f"/home/ubuntu/.vamp_{folder}.md","w").write((cur.rstrip() if cur.strip() else f"# {folder} — eval\n") + "\n" + vsec)
subprocess.run(["aws","s3","cp",f"/home/ubuntu/.vamp_{folder}.md",f"{dst}/eval_scores.md","--region","eu-south-1"], capture_output=True)
print(f"APPENDED vampire to {dst}/eval_scores.md")
