"""Post-training diagnostics only. Identify lexical differences in earned rewards."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from supervision import binary_grpo as run
from supervision import compute
from supervision.benchmark import decode
from supervision.solver import leaves, parse


def renaming(gold, text):
    """Find a global, one-to-one predicate renaming. Preserve arguments and syntax."""

    def signature(doc):
        codes = {}

        def canonical(ast):
            if ast[0] == "pred":
                return "pred", codes.setdefault(ast[1], len(codes)), ast[2]
            return ast[0], tuple(canonical(x) for x in ast[1:])

        pre, goal = decode(doc)
        forms = tuple((vs, canonical(ast)) for vs, ast in map(parse, [*pre, goal]))
        return forms, codes

    try:
        a, left = signature(gold)
        b, right = signature(text)
    except (ValueError, RecursionError, IndexError):
        return None
    if a != b or any(left[k] != right[k] for k in left.keys() & right.keys()):
        return None
    return {u: v for u, v in zip(left, right, strict=True) if u != v}


def vocabulary(refs):
    """Source file counts and naming patterns in the 64 selected ProverQA items."""
    target = ("appreciate_tradition", "appreciates_tradition")
    source = Counter()
    for level in ("easy", "medium", "hard"):
        raw = json.loads((Path("data/pq") / (level + ".json")).read_text())
        for x in raw:
            for line in [*x["nl2fol"].values(), x["conclusion_fol"]]:
                source.update(p for _, p, _ in leaves(parse(line)[1]) if p in target)
    bank = defaultdict(set)
    uses = Counter()
    for key, doc in refs.items():
        if not key.startswith("proverqa:"):
            continue
        p, q = decode(doc)
        for f in [*p, q]:
            for _, pred, _ in leaves(parse(f)[1]):
                bank[pred].add(key)
                if pred.startswith(("appreciate_", "appreciates_")):
                    uses[pred] += 1
    pairs = []
    for pred in sorted(bank):
        word, sep, rest = pred.partition("_")
        alternative = word + "s" + sep + rest
        if alternative in bank:
            pairs.append(
                {
                    "base": pred,
                    "plus_s": alternative,
                    "base_ids": sorted(bank[pred]),
                    "plus_s_ids": sorted(bank[alternative]),
                    "same_world": sorted(bank[pred] & bank[alternative]),
                }
            )
    normalization = run.lines(Path("data/supervision/proverqa_normalizations.jsonl"))
    cleaned = {
        x["world"]: x["mapping"] for x in normalization if x["world"] + ":q" in refs
    }
    return {
        "source_counts": {k: source[k] for k in target},
        "training_ids": {k: sorted(bank.get(k, set())) for k in target},
        "training_appreciate": dict(uses),
        "plus_s_pairs": pairs,
        "cleaned_before_training": cleaned,
    }


def diagnose(samples, refs):
    groups = defaultdict(list)
    for row in samples:
        groups[row["step"], row["id"]].append(row)
    out = Counter(mixed_all_failures_renamed=0, renamed_rejections=0)
    changed = []
    for (step, k), items in groups.items():
        assert len(items) == 4
        ref = refs[k]
        scores = {x["reward"] for x in items}
        out["groups"] += 1
        out["mixed"] += len(scores) == 2
        rejected = []
        for r in items:
            out["rollouts"] += 1
            raw = ref == r["text"]
            out["exact_text"] += raw
            out["passes"] += r["reward"]
            assert not raw or r["reward"]
            if not r["reward"]:
                mapping = renaming(ref, r["text"])
                out["renamed_rejections"] += bool(mapping)
                rejected.append(mapping)
        if len(scores) == 2 and all(rejected):
            out["mixed_all_failures_renamed"] += 1
            changed.append({"step": step, "id": k, "renamings": rejected})
    return {"summary": dict(out), "details": changed}


if __name__ == "__main__":
    _, refs, _ = run.inputs()
    samples = run.lines(run.MODEL / "samples.jsonl")
    result = diagnose(samples, refs)
    if (run.ROOT / "audit.json").exists():
        compute.save(run.ROOT / "vocabulary.json", vocabulary(refs))
        assert result["summary"]["mixed"] == run.read(run.ROOT / "audit.json")["mixed"]
        compute.save(run.ROOT / "diagnostics.json", result)
    print(json.dumps(result, indent=2))
