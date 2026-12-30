"""One 192-problem, gold-FOL-only GRPO continuation and its development evaluation."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch
import z3

from . import binary_reward, compute, regimes, train
from .benchmark import SETS, dataset
from .run_regimes import exclusive

SEED, N = 73, 64
COUNT = N * len(SETS)
BUDGET = compute.target(N)
ROOT = Path("runs/binary_grpo/s73/n64")
MODEL = ROOT / "grpo"
SFT = compute.path(SEED, N, "sft")
INITIAL = regimes.path(SEED, N, "sft")


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def inputs():
    _, _, data, meta = regimes.prepare("sft", N, SEED)
    ids = [x["id"] for x in data]
    assert ids == read(compute.work(SEED) / "paired_budgets.json")[str(N)]
    assert len(set(ids)) == len({r["world"] for r in data}) == COUNT
    assert not set(ids).intersection(read(Path("supervision/test_ids.json")))
    assert not set(ids).intersection(
        x["id"] for ds in SETS for x in dataset(ds, "dev", 32, "prompt")
    )
    assert meta["verdicts_used"] == 0 and meta["fol_used"] == COUNT
    parent, seconds, digest = compute.prefix(SEED, N, "sft_grpo", ids)
    cost = compute.prefix_flops(parent)
    assert parent == str(INITIAL) and 0 < cost < BUDGET
    assert read(SFT / "recipe.json")["experiment"]["prefix_sha256"] == digest
    refs = {x["id"]: x.pop("reference") for x in data}
    assert all("y" not in x and "reference" not in x for x in data)
    meta.update(
        arm="sft_grpo_binary_fol",
        reward=binary_reward.VERSION,
        z3=z3.get_version_string(),
        reference_sha256=hashlib.sha256(
            json.dumps(refs, sort_keys=True).encode()
        ).hexdigest(),
        prefix_sha256=digest,
        prefix_seconds=seconds,
        prefix_flops=cost,
        target_flops=BUDGET,
        budget_unit="flops",
    )
    return data, refs, meta


class Recorder:
    rollout = staticmethod(train.generate)

    def __init__(self, refs, root=MODEL):
        self.root = root
        self.refs = refs
        self.visits = 0

    def binary_fol(self, row, text):
        return binary_reward.check(row["dataset"], self.refs[row["id"]], text)

    def example(self, *args):
        pass

    def batch(self, net, opt, pack, report, recipe):
        self.visits += len(pack)
        path = self.root / f"step{report['step']:04d}"
        with torch.random.fork_rng(devices=[0]):
            net.save_pretrained(path)
        compute.save(
            path / "recipe.json",
            dict(
                recipe,
                steps=report["step"],
                stage_flops=report["cumulative_stage_flops"],
                epochs=self.visits / len(recipe["ids"]),
                intermediate=True,
            ),
        )


def preflight():
    data, refs, meta = inputs()
    baseline = compute.audit(SEED, N, "sft", meta["ids"])
    assert baseline["matched"] and baseline["prefix_flops"] == meta["prefix_flops"]
    grade = Recorder(refs).binary_fol
    by_id = {x["id"]: x for x in data}
    for x in data:
        assert grade(x, refs[x["id"]]) == (1, "equivalent")
    # The frozen rollout bank is for diagnostics only. Read just ID, step and text.
    archive = compute.path(SEED, N, "sft_grpo") / "samples.jsonl"
    groups = defaultdict(list)
    reason = Counter()
    for row in lines(archive):
        key = row["id"]
        reward, why = grade(by_id[key], row["text"])
        reason[why] += 1
        groups[row["step"], key].append(reward)
    assert set(refs) == {key for _, key in groups}
    assert all(len(g) == train.GROUP for g in groups.values())
    counts = Counter(sum(g) for g in groups.values())
    check = {
        "self_checks": len(refs),
        "archived_groups": len(groups),
        "reason": dict(reason),
        "num_passed_per_group": dict(counts),
        "mixed": sum(0 < sum(g) < train.GROUP for g in groups.values()),
        "continued_sft_flops": baseline["flops"],
        "prefix_flops": meta["prefix_flops"],
        "grpo_budget": BUDGET - meta["prefix_flops"],
        "version": meta["reward"],
    }
    compute.save(ROOT / "preflight.json", check)
    print(check, flush=True)


def fit():
    if MODEL.exists():
        raise FileExistsError(f"Inspect existing run at {MODEL}")
    data, refs, meta = inputs()
    assert read(ROOT / "preflight.json")["version"] == meta["reward"]
    train.fit(
        "grpo",
        N,
        SEED,
        MODEL,
        str(INITIAL),
        compute.LRS["grpo"],
        data=data,
        metadata=meta,
        batch_size=compute.BATCH_SIZE,
        flop_budget=BUDGET - meta["prefix_flops"],
        observer=Recorder(refs),
    )


def audit():
    data, refs, meta = inputs()
    grade = Recorder(refs).binary_fol
    result = audit_continuation(MODEL, INITIAL, data, meta, grade)
    compute.save(ROOT / "audit.json", result)
    print(result, flush=True)


def audit_continuation(model, initial, data, meta, grade):
    recipe = read(model / "recipe.json")
    assert recipe["experiment"] == meta and recipe["ids"] == meta["ids"]
    assert recipe["base"] == train.STUDENT and recipe["seed"] == SEED
    assert recipe["ad"] == str(initial) and recipe["mode"] == "grpo"
    assert not recipe["teacher"] and recipe["group"] == train.GROUP == 4
    assert recipe["batch"] == compute.BATCH_SIZE and recipe["lr"] == compute.LRS["grpo"]
    assert "min_visits" not in recipe
    log = lines(model / "train.jsonl")
    assert len(log) == recipe["steps"]
    amounts = compute.audit_flops(N, recipe, log, recipe["ad"])
    seen = [key for row in log for key in row["ids"]]
    assert set(seen) == set(meta["ids"]) and len(seen) / COUNT == recipe["epochs"]
    for epoch, start in enumerate(range(0, len(seen), COUNT)):
        order = [x["id"] for x in train.balanced_epoch(data, SEED, epoch)]
        chunk = seen[start : start + COUNT]
        assert chunk == order[: len(chunk)]
    samples = lines(model / "samples.jsonl")
    assert len(samples) == train.GROUP * len(seen)
    by_id = {r["id"]: r for r in data}
    offset = 0
    dist = {ds: Counter() for ds in SETS}
    for step, row in enumerate(log):
        assert row["step"] == step + 1 and row["teacher_tokens"] == 0
        assert (model / f"step{step + 1:04d}" / "adapter_model.safetensors").exists()
        counts = Counter()
        for key in row["ids"]:
            group = samples[offset : offset + train.GROUP]
            offset += train.GROUP
            for r in group:
                assert r["id"] == key and r["step"] == step and "prediction" not in r
                assert grade(by_id[key], r["text"]) == (r["reward"], r["reason"])
                counts["input_tokens"] += r["prompt_tokens"]
                counts["tokens"] += r["response_tokens"]
            hits = sum(s["reward"] for s in group)
            counts["reward_sum"] += hits
            dist[by_id[key]["dataset"]][hits] += 1
            if 0 < hits < train.GROUP:
                counts["variable_groups"] += 1
                counts["mixed_positions"] += sum(
                    s["prompt_tokens"] + s["response_tokens"] - 1 for s in group
                )
                counts["mixed_responses"] += sum(s["response_tokens"] for s in group)
        for field in (
            "input_tokens",
            "tokens",
            "reward_sum",
            "mixed_positions",
            "mixed_responses",
            "variable_groups",
        ):
            assert counts[field] == row[field], (field, step)
    result = dict(
        amounts,
        matched=compute.matched(amounts["flops"], N),
        steps=len(log),
        visits=len(seen),
        unique=len(set(seen)),
        rollouts=len(samples),
        updates=sum(r["updates"] for r in log),
        mixed=sum(r["variable_groups"] for r in log),
        by_dataset=dist,
        reasons=Counter(r["reason"] for r in samples),
        stage_seconds=log[-1]["seconds"],
        prefix_sha256=meta["prefix_sha256"],
    )
    return result


def run():
    with exclusive(SEED, False) as (check, invoke):
        check()
        if not (MODEL / "recipe.json").exists():
            preflight()
            invoke("supervision.binary_grpo", "fit")
        check()
        audit()
        if not (MODEL / "dev.metrics.json").exists():
            invoke("supervision.binary_grpo", "score")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "run", "fit", "audit", "score"))
    parser.add_argument("--seed", type=int, choices=[SEED], default=SEED)
    args = parser.parse_args()
    if args.action == "score":
        if not (MODEL / "dev.metrics.json").exists():
            train.evaluate(MODEL, "dev", 32, layout="schema")
    else:
        {"preflight": preflight, "run": run, "fit": fit, "audit": audit}[args.action]()
