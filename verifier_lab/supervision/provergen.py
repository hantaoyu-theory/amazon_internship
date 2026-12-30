"""Construct a verdict-only view of the ProverGen training file without exposing rationales."""

import json
import random
import re
from collections import Counter
from pathlib import Path

SOURCE = Path("data/pq/provergen-5000.json")
START = "Context:\n"
QUESTION = (
    "\n\nQuestion: Based on the above information, is the following statement true, "
)
THREE = "A) True\nB) False\nC) Uncertain\n"
TWO = "A) True\nB) False\n"
MAP = {"A": "True", "B": "False", "C": "Unknown"}


def sentences(context):
    """Split the generated stories, retaining titles and internal Ph.D. periods."""
    return [
        s
        for s in re.split(
            r"(?<!Dr\.)(?<!Mr\.)(?<!Mrs\.)(?<!Ms\.)(?<!Prof\.)(?<=\.)\s+(?=[A-Z])",
            context.strip(),
        )
        if s
    ]


def signature(context):
    """Ignore case, punctuation, spacing and premise order, retaining duplicates."""
    parts = sentences(context)
    return tuple(
        sorted(s for p in parts if (s := " ".join(re.findall(r"\w+", p.casefold()))))
    )


def parse_question(text):
    assert text.startswith(START)
    context, tail = text[len(START) :].split(QUESTION)
    query, opts = tail.split("\n\nOptions:\n")
    kind, statement = query.split("? ", 1)
    assert (kind, opts) in (("false, or uncertain", THREE), ("or false", TWO))
    assert statement.strip()
    return context.strip(), statement.strip(), opts == THREE


def candidates(seed):
    """Deduplicate prompts and sample before reading any answers."""
    from . import benchmark, clean_run

    with clean_run.cleaned():
        blocked = {
            signature(r["context"])
            for split in ("train", "dev", "test")
            for r in benchmark.rows("proverqa", split, "prompts")
        }
    assert len(blocked) == 1500
    data = json.loads(SOURCE.read_text())
    items = {}
    counts = Counter()
    for i, x in enumerate(data):
        c, q, tri = parse_question(x["instruction"])
        if not tri:
            counts["binary"] += 1
            continue
        sig = signature(c)
        if not sig:
            counts["empty"] += 1
        elif sig in blocked:
            counts["overlap"] += 1
        elif sig in items:
            counts["duplicate"] += 1
        else:
            items[sig] = (i, c, q)
    assert len(items) + sum(counts.values()) == len(data) == 5000
    chosen = list(items.values())
    rng = random.Random(f"verifier-lab-v1:{seed}:provergen:train")
    rng.shuffle(chosen)
    rows = []
    for i, c, q in chosen:
        world = f"provergen:train:{i}"
        # Three explanations contain literal line breaks inside a JSON string.
        y = MAP[json.loads(data[i]["output"], strict=False)["answer"]]
        rows.append(
            {
                "dataset": "proverqa",
                "id": world + ":q",
                "world": world,
                "context": c,
                "statement": q,
                "y": y,
                "layout": "schema",
            }
        )
    return rows, {
        "total": len(data),
        "binary": counts["binary"],
        "empty": counts["empty"],
        "overlap": counts["overlap"],
        "duplicate": counts["duplicate"],
        "eligible": len(rows),
    }


if __name__ == "__main__":
    rows, stats = candidates(73)
    print(stats)
    for n in (38, 1024, len(rows)):
        print(n, Counter(x["y"] for x in rows[:n]))
