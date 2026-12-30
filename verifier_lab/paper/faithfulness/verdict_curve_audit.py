"""Replay the binary source-label rewards from the actual saved GRPO samples."""

import argparse
import math
from collections import Counter
from functools import lru_cache

from supervision import benchmark, flops, train
from supervision import verdict_curve as exp

from .verdict_curve import DS, ROOT, checks, export_csv, solo


@lru_cache(maxsize=12000)
def verify(uid, text):
    pred = benchmark.outcome(DS, text)
    if pred in solo.VALID:
        p, q = benchmark.decode(text)
        assert checks.z3_verify((DS, uid, p, [q], [pred])) == (DS, 1)
    return pred


def group(batch, uid, step, y):
    assert len(batch) == 4 and y in solo.VALID
    scores = []
    for x in batch:
        assert x["id"] == uid and x["step"] == step and "reward" not in x
        pred = verify(uid, x["text"])
        assert pred == x["prediction"]
        scores.append(int(pred == y))
    assert len({x["prompt_tokens"] for x in batch}) == 1
    hits = sum(scores)
    mixed = 0 < hits < 4
    assert all(bool(a) == mixed for a in train.advantages(scores))
    return hits, mixed


def competition(draws, label):
    """Separate comparisons against another verdict from those against failures only."""
    valid = {x["prediction"] for x in draws if x["prediction"] in solo.VALID}
    if label not in valid:
        return "all_wrong"
    if len(valid) > 1:
        return "different_verdicts"
    if all(x["prediction"] == label for x in draws):
        return "all_correct"
    return "failures_only"


def audit(n, k):
    data, spec = exp.inputs(n, k)
    folder = exp.dest(n, k)
    root = folder / "grpo"
    recipe = exp.read(root / "recipe.json")
    assert all(recipe[key] == value for key, value in spec.items())
    assert recipe["grpo_fol_used"] == 0 and not recipe["teacher"]
    raw = checks.lines(root / "samples.jsonl")
    logs = checks.lines(root / "train.jsonl")
    assert len(raw) == k * 4 and len(logs) == spec["steps"]
    assert len(set(exp.ids(data))) == k
    before = spec["start"]["adapter"]
    first = checks.lines(exp.dest(n, 16) / "grpo/samples.jsonl")
    assert [r["id"] for r in raw[:64]] == [r["id"] for r in first]
    initial_matches = sum(a == b for a, b in zip(first, raw[:64], strict=True))
    groups = []
    pos = 0
    for i, r in enumerate(logs):
        d = root / f"step{i + 1:04d}"
        hashes = exp.read(d / "complete.json")
        for fname, h in hashes.items():
            assert exp.sha(d / fname) == h
        assert r == exp.read(d / "batch.json")
        assert r["step"] == i + 1 and not r["teacher_tokens"]
        assert r["lr"] == spec["lr"] * (1 - 0.8 * i / spec["steps"])
        assert r["prompts"] == 4 * spec["batches"][i] == len(r["ids"]) * 4
        assert (
            checks.lines(d / "samples.jsonl") == raw[pos * 4 : pos * 4 + r["prompts"]]
        )
        sums = Counter()
        for uid in r["ids"]:
            x = data[pos]
            assert x["id"] == uid and "reference" not in x
            draws = raw[4 * pos : 4 * (pos + 1)]
            hits, mixed = group(draws, uid, i, x["y"])
            groups.append(
                {
                    "train_n": n,
                    "verdicts": k,
                    "visit": pos + 1,
                    "batch": i + 1,
                    "id": uid,
                    "source": uid.split(":")[0],
                    "label": x["y"],
                    "hits": hits,
                    "mixed": int(mixed),
                    "comparison": competition(draws, x["y"]),
                    "valid": sum(z["prediction"] in solo.VALID for z in draws),
                    "distinct_texts": len({z["text"] for z in draws}),
                }
            )
            sums["successes"] += hits
            sums["variable_groups"] += int(mixed)
            for z in draws:
                sums["valid"] += int(z["prediction"] in solo.VALID)
                sums["tokens"] += z["response_tokens"]
                sums["input_tokens"] += z["prompt_tokens"]
                sums["mixed_positions"] += int(mixed) * (
                    z["prompt_tokens"] + z["response_tokens"] - 1
                )
                sums["mixed_responses"] += int(mixed) * z["response_tokens"]
            pos += 1
        for field, total in sums.items():
            assert r[field] == total, (n, k, i, field, total, r[field])
        assert r["flops"] == flops.estimate("grpo", r)
        updated = bool(sums["variable_groups"])
        assert r["updates"] == 2 * int(updated)
        if updated:
            assert math.isfinite(r["grad"]) and r["grad"] > 0
        after = hashes[exp.ADAPTER]
        if i or updated:
            assert (before != after) == updated
        before = after
    assert pos == k and exp.sha(root / exp.ADAPTER) == before
    assert sum(sum(r["flops"].values()) for r in logs) == recipe["stage_flops"]
    assert sum(r["updates"] for r in logs) == recipe["updates"]
    if (folder / "evaluation.json").is_file():
        meta = exp.read(folder / "evaluation.json")
        assert (
            meta["active"]
            and meta["adapter"] == before
            and meta["start_sha256"] == spec["start"]["adapter"]
        )
        assert exp.sha(folder / "dev.jsonl") == meta["outputs_sha256"]
    counts = Counter(g["hits"] for g in groups)
    kind = Counter(g["comparison"] for g in groups)
    assert kind["all_correct"] == counts[4] and kind["all_wrong"] == counts[0]
    result = dict(
        train_n=n,
        verdicts=k,
        rollouts=len(raw),
        updates=recipe["updates"],
        batches=len(logs),
        flops=recipe["stage_flops"],
        seconds=sum(x["seconds"] for x in logs),
        matched_first_samples=initial_matches,
        valid=sum(g["valid"] for g in groups),
        correct=sum(g["hits"] for g in groups),
        all_fail=counts[0],
        all_pass=counts[4],
        mixed=k - counts[0] - counts[4],
        mixed_with_other_verdict=kind["different_verdicts"],
        mixed_vs_failures_only=kind["failures_only"],
        source_provergen=sum(g["source"] == "provergen" for g in groups),
        **{f"groups_{j}_hits": counts[j] for j in range(5)},
    )
    assert result["mixed"] == sum(g["mixed"] for g in groups)
    assert result["mixed"] == kind["different_verdicts"] + kind["failures_only"]
    return result, groups


def run(final=False):
    plan = exp.preflight()
    stats = []
    records = []
    for n, k in plan["jobs"]:
        if (exp.dest(n, k) / "grpo/recipe.json").exists():
            row, groups = audit(n, k)
            stats.append(row)
            records.extend(groups)
            print(
                n,
                k,
                row["rollouts"],
                row["correct"],
                row["mixed"],
                row["updates"],
                row["matched_first_samples"],
                flush=True,
            )
    if final:
        assert len(stats) == len(plan["jobs"])
        assert len(records) == sum(k for n, k in plan["jobs"])
        assert (ROOT / "finished.json").exists()
    if stats:
        export_csv(ROOT / "training.csv", stats)
        export_csv(ROOT / "groups.csv", records)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true")
    run(**vars(parser.parse_args()))
