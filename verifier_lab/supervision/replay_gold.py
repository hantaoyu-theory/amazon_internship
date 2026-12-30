"""Offline gold-FOL reward check on training groups and previously reviewed dev outputs."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from . import compute, regimes
from .benchmark import SETS, outcome, render
from .gold_reward import score

ROOT = Path("runs/allocate192/s73")


def training(run):
    prefix = Path(f"runs/{run}/s73/n64/sft_grpo")
    reference = {x["id"]: x["reference"] for x in regimes.prepare("sft", 64, 73)[2]}
    verdict = {x["id"]: x["y"] for x in regimes.prepare("grpo", 64, 73)[2]}
    groups = defaultdict(list)
    for x in map(json.loads, (prefix / "samples.jsonl").read_text().splitlines()):
        key = x["id"]
        ds = key.split(":")[0]
        assert outcome(ds, x["text"]) == x["prediction"]
        reward = score(ds, reference[key], verdict[key], x["text"], x["prediction"])
        groups[x["step"], key].append((int(x["prediction"] == verdict[key]), reward))
    assert set(reference) == set(verdict) == {k for _, k in groups}
    tally = {ds: Counter() for ds in SETS}
    detail = []
    for (step, key), g in groups.items():
        assert len(g) == 4
        label, rich = zip(*g, strict=True)
        counts = tally[key.split(":")[0]]
        counts["total"] += 1
        counts["verdict_active"] += len(set(label)) > 1
        counts["gold_active"] += len(set(rich)) > 1
        counts["all_right"] += all(label)
        if len(set(label)) == 1 and len(set(rich)) > 1:
            counts["split_right" if all(label) else "split_wrong"] += 1
            detail.append({"id": key, "step": step, "verdict": label, "reward": rich})
        if len(set(label)) > 1:
            assert len(set(rich)) > 1
    tally["all"] = sum(tally.values(), Counter())
    compute.save(ROOT / f"replay_{run}.json", {"tally": tally, "changed": detail})
    return tally


def reviewed():
    from paper.faithfulness import paired

    sources = paired.source_views()
    runs = paired.load_runs(sources)
    old, new = paired.annotations(sources, runs)
    seen = {}
    out = Counter()
    for arm in ("sft", "sft_grpo"):
        for k, x in runs[192, arm].items():
            identity = paired.identity(k, x)
            if identity in seen:
                continue
            s = sources[k]
            reward = score(
                s["dataset"], render(s["ref"]), s["verdict"], x["text"], x["prediction"]
            )
            reading = (old | new)[identity]["reading"]
            seen[identity] = {
                "id": k,
                "text_sha256": identity[1],
                "reading": reading,
                "reward": reward,
                "correct": x["correct"],
            }
            out[reading] += 1
            if x["correct"]:
                out[reading + "_correct"] += 1
            if reward == 1:
                out[reading + "_full_reward"] += 1
    compute.save(
        ROOT / "calibration.json", {"tally": out, "examples": list(seen.values())}
    )
    return out


if __name__ == "__main__":
    for run in ("flops", "curves"):
        print(run, training(run))
    print("previous review", reviewed())
