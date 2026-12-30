"""Collect a frozen student pool using only inputs and verdicts. The first n tasks per dataset form a nested budget."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import torch

from .benchmark import SETS, dataset, outcome
from .train import STUDENT, generate, load, tokens, write

BASE = Path("runs/regimes")
K = 4


def prompts(n, seed, mode="grpo"):
    groups = [dataset(ds, "train", n, mode, seed, offset=0) for ds in SETS]
    return [r for group in zip(*groups, strict=True) for r in group]


def summarize(pool):
    report = {}
    for ds in (*SETS, "all"):
        g = [r for r in pool if ds == "all" or r["dataset"] == ds]
        if not g:
            continue
        counts = Counter(
            sum(s["prediction"] == r["y"] for s in r["samples"]) for r in g
        )
        report[ds] = {
            "n": len(g),
            "none": counts[0],
            "mixed": len(g) - counts[0] - counts[K],
            "all": counts[K],
            "valid": sum(
                s["prediction"] in ("True", "False", "Unknown")
                for r in g
                for s in r["samples"]
            ),
            "correct": sum(num * c for num, c in counts.items()),
            "tokens": sum(s["tokens"] for r in g for s in r["samples"]),
        }
    return report


def collect(n, seed, layout=False):
    folder = (
        BASE / ("schema" if layout == "schema" else "layout") if layout else BASE
    ) / f"s{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / "pool.jsonl"
    examples = prompts(n, seed)
    if layout:
        for r in examples:
            r["layout"] = layout
    assert all("reference" not in r for r in examples)
    pool = (
        [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []
    )
    offset = len(pool)
    assert [r["id"] for r in pool] == [r["id"] for r in examples[:offset]]
    if offset < n * 3:
        model, tok = load(STUDENT)
        start = time.monotonic()
        prev = pool[-1]["elapsed"] if pool else 0.0
        with p.open("a") as f:
            for i in range(offset, len(examples), 12):
                if Path("STOP").exists():
                    return
                pack = examples[i : i + 12]
                torch.manual_seed(seed * 100000 + i)
                ys = generate(
                    model, tok, [tokens(tok, r) for r in pack for _ in range(K)]
                )
                texts = tok.batch_decode(ys, skip_special_tokens=True)
                for j, r in enumerate(pack):
                    samples = [
                        {
                            "text": texts[k],
                            "tokens": len(ys[k]),
                            "prediction": outcome(r["dataset"], texts[k]),
                        }
                        for k in range(j * K, (j + 1) * K)
                    ]
                    record = {
                        "id": r["id"],
                        "dataset": r["dataset"],
                        "y": r["y"],
                        "samples": samples,
                        "elapsed": round(time.monotonic() - start + prev, 2),
                    }
                    write(f, record)
                    pool.append(record)
                print(
                    len(pool), summarize(pool)["all"], pool[-1]["elapsed"], flush=True
                )
    assert len(pool) == len(examples) == n * 3
    out = {
        str(b): summarize(pool[: 3 * b])
        for b in sorted({16, 64, 256, 1024, n})
        if b <= n
    }
    (folder / "coverage.json").write_text(json.dumps(out, indent=2))
    print(out, flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--n", type=int, default=64)
    a.add_argument("--seed", type=int, default=73)
    prompts_group = a.add_mutually_exclusive_group()
    prompts_group.add_argument("--layout", action="store_true")
    prompts_group.add_argument("--schema", action="store_true")
    args = a.parse_args()
    collect(args.n, args.seed, "schema" if args.schema else args.layout)
