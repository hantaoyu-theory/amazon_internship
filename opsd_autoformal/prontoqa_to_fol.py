#!/usr/bin/env python3
"""Convert extraordinarylab/pronto-qa NL -> our FOL format, ROUND-TRIP FILTER (keep only rows whose
gold FOL proves the gold answer through the scorer), and sample a clean 1200-train / 300-test to
match ProverQA/PW parity. Faithful by construction: bad conversions are dropped, never trained on."""
import json, re, glob, sys, random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, "/home/ubuntu/hantaoyu/opsd_autoformal/core")
from fol_to_tptp import verdict_e
from datasets import Dataset

def sing(w):                       # impuses->impus, wumpuses->wumpus; adjectives unchanged
    return w[:-2] if w.endswith("uses") else w
def P(w):                          # predicate name: Capitalized singular
    s = sing(w); return s[0].upper() + s[1:]

RE_FACT  = re.compile(r"^([A-Z]\w*) is an? (\w+)$")                     # Max is a vumpus
RE_EVERY = re.compile(r"^(?:Each|Every) (\w+) is (?:an? )?(not )?(\w+)$")# Each lorpus is (a) (not) wumpus
RE_PLUR  = re.compile(r"^(\w+) are (not )?(\w+)$")                       # Numpuses are (not) wooden
RE_QUERY = re.compile(r"^([A-Z]\w*) is (not )?(\w+)$")                   # Max is (not) wooden

def parse_premise(s):
    m = RE_FACT.match(s)
    if m and m.group(1) not in ("Each", "Every", "True"):
        return f"{P(m.group(2))}({m.group(1)})"
    m = RE_EVERY.match(s)
    if m:
        neg = "¬" if m.group(2) else ""
        return f"∀x ({P(m.group(1))}(x) → {neg}{P(m.group(3))}(x))"
    m = RE_PLUR.match(s)
    if m and m.group(1) not in ("Each", "Every"):
        neg = "¬" if m.group(2) else ""
        return f"∀x ({P(m.group(1))}(x) → {neg}{P(m.group(3))}(x))"
    return None

def convert(question, answer):
    parts = question.split("True or false:")
    if len(parts) != 2: return None
    prem_txt = parts[0].strip().rstrip(".")
    q_txt = parts[1].strip().rstrip(".")
    sents = [s.strip() for s in prem_txt.split(". ") if s.strip()]
    fols = []
    for s in sents:
        f = parse_premise(s)
        if f is None: return None          # any unparseable premise -> drop whole row
        fols.append(f)
    mq = RE_QUERY.match(q_txt)
    if not mq: return None
    name, neg, predw = mq.group(1), bool(mq.group(2)), mq.group(3)
    stmt_true = (str(answer).strip().lower() == "true")
    pred_true = (not stmt_true) if neg else stmt_true      # normalize query to positive predicate
    return {
        "id": None, "difficulty": "prontoqa",
        "ctx": prem_txt + ".",
        "q": f"{name} is {predw}.",
        "gold_answer": "True" if pred_true else "False",
        "gold_fol_premises": fols,
        "gold_fol_conclusion": f"{P(predw)}({name})",
    }

def roundtrip(r):
    try:
        v, _ = verdict_e(r["gold_fol_premises"], r["gold_fol_conclusion"], timeout=5)
        return str(v) == str(r["gold_answer"])
    except Exception:
        return False

base = glob.glob("/opt/dlami/nvme/hantaoyu/hf_cache/datasets/extraordinarylab___pronto-qa/default/0.0.0/*")[0]
def load(split):
    ds = Dataset.from_file(glob.glob(f"{base}/pronto-qa-{split}.arrow")[0])
    return [convert(ds[i]["question"], ds[i]["answer"]) for i in range(len(ds))]

random.seed(0)
out = {}
for split, need in (("train", 1200), ("test", 300)):
    cand = [r for r in load(split) if r is not None]
    with ProcessPoolExecutor(max_workers=48) as ex:
        ok = list(ex.map(roundtrip, cand, chunksize=8))
    clean = [r for r, o in zip(cand, ok) if o]
    print(f"{split}: converted {len(cand)} , round-trip-clean {len(clean)} "
          f"({100*len(clean)/max(1,len(cand)):.1f}%) , labels {Counter(r['gold_answer'] for r in clean)}")
    random.shuffle(clean)
    picked = clean[:need]
    for i, r in enumerate(picked): r["id"] = f"pronto_{split}_{i}"
    print(f"  -> picked {len(picked)} (target {need}) , labels {Counter(r['gold_answer'] for r in picked)}")
    out[split] = picked

json.dump(out["train"], open("data/prontoqa_train.json", "w"), ensure_ascii=False)
json.dump(out["test"],  open("data/prontoqa_test.json",  "w"), ensure_ascii=False)
print("WROTE data/prontoqa_train.json", len(out["train"]), "/ data/prontoqa_test.json", len(out["test"]))
