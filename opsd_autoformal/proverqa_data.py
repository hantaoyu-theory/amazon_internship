"""
ProverQA data prep for translation-privilege OPSD.

Loads the 1500 clean dev triples (NL context+question, gold FOL, answer), partitions into
train/test stratified by difficulty, and exposes:
  - the NL problem (context + question)
  - the GOLD FOL (premises from nl2fol + conclusion_fol)  -> the PRIVILEGE / distillation target
  - the gold ANSWER (True/False/Unknown)                  -> the answer-match verification label

Answer mapping: A=True, B=False, C=Uncertain->Unknown (confirmed from options field).
"""
import json, os, random
from huggingface_hub import hf_hub_download

ANS = {"A": "True", "B": "False", "C": "Unknown"}


def _load_split(fn):
    p = hf_hub_download(repo_id="opendatalab/ProverQA", filename=fn, repo_type="dataset")
    return json.load(open(p))


def load_proverqa():
    """Return list of dicts: {id, difficulty, ctx, q, gold_answer, gold_fol_premises(list),
    gold_fol_conclusion, nl2fol(dict)}."""
    out = []
    for diff in ["easy", "medium", "hard"]:
        for ex in _load_split(f"dev/{diff}.json"):
            ans = ANS.get(str(ex["answer"]).strip(), str(ex["answer"]))
            out.append({
                "id": ex["id"], "difficulty": diff,
                "ctx": ex["context"], "q": ex["question"],
                "gold_answer": ans,
                "nl2fol": ex["nl2fol"],
                "gold_fol_premises": list(ex["nl2fol"].values()),
                "gold_fol_conclusion": ex["conclusion_fol"],
            })
    return out


def gold_fol_block(item):
    """Render the gold FOL as a clean premises+conclusion block (the privilege target text)."""
    prem = "\n".join(item["gold_fol_premises"])
    return f"{prem}\n⊢ {item['gold_fol_conclusion']}"


def partition(items, test_frac=0.2, seed=0):
    """Stratified train/test split by difficulty."""
    rng = random.Random(seed)
    by_diff = {}
    for it in items:
        by_diff.setdefault(it["difficulty"], []).append(it)
    train, test = [], []
    for diff, group in by_diff.items():
        g = group[:]; rng.shuffle(g)
        k = int(len(g) * test_frac)
        test += g[:k]; train += g[k:]
    rng.shuffle(train); rng.shuffle(test)
    return train, test


if __name__ == "__main__":
    items = load_proverqa()
    import collections
    print(f"loaded {len(items)} ProverQA examples")
    print("by difficulty:", dict(collections.Counter(i["difficulty"] for i in items)))
    print("by answer:", dict(collections.Counter(i["gold_answer"] for i in items)))
    tr, te = partition(items)
    print(f"train {len(tr)}  test {len(te)}")
    print("\n=== sample gold FOL block ===")
    print("CTX:", items[600]["ctx"][:200])
    print("Q:", items[600]["q"][:150])
    print("ANSWER:", items[600]["gold_answer"])
    print("GOLD FOL:\n" + gold_fol_block(items[600]))
    os.makedirs("results", exist_ok=True)
    json.dump(tr, open("results/proverqa_train.json", "w"))
    json.dump(te, open("results/proverqa_test.json", "w"))
    print(f"\nwrote results/proverqa_train.json ({len(tr)}), results/proverqa_test.json ({len(te)})")
