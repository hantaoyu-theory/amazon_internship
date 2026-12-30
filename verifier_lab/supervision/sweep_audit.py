"""Reconcile saved adapters, prompts, rollout rewards, group advantages and compute."""

import argparse
import math
from collections import Counter
from itertools import islice

from . import binary_reward, clean_names, clean_run, compute, flops, train
from .clean_sweep import (
    ADAPTER,
    BUDGET,
    COUNT,
    EPOCHS,
    ROOT,
    SEED,
    VERIFIED,
    N,
    cost,
    end,
    lines,
    output,
    preflight,
    read,
    start,
)


def summary(groups):
    hist = Counter(hits for k, hits in groups)
    keys = {k for k, _ in groups}
    counts = {
        "visits": len(groups),
        "unique": len(keys),
        "samples": len(groups) * 4,
        "passes": sum(h for _, h in groups),
        "all_pass": hist[4],
        "all_fail": hist[0],
        "mixed": len(groups) - hist[4] - hist[0],
        "unique_mixed": len({k for k, h in groups if 0 < h < 4}),
    }
    return counts


def summarize(groups):
    return {
        ds: summary([(k, h) for k, h in groups if ds == "all" or k.split(":")[0] == ds])
        for ds in (*train.SETS, "all")
    }


def budget(epoch, rows, recipe):
    prefix = cost(epoch)
    target = BUDGET - prefix
    assert (
        recipe["stage_target_flops"] == target and recipe["estimator"] == flops.VERSION
    )
    spent = visits = 0
    breakdown = Counter()
    minimum = COUNT if epoch == 3 else 1
    assert recipe.get("min_visits", COUNT) == minimum

    def expected():
        return flops.batch_count(
            target - spent,
            spent,
            visits,
            minimum,
            COUNT - visits % COUNT,
            compute.BATCH_SIZE,
        )

    for r in rows:
        assert r["lr"] == recipe["lr"] * (1 - 0.8 * min(1.0, spent / target))
        assert expected() == len(r["ids"]) > 0 and r["prompts"] == 4 * len(r["ids"])
        values = flops.estimate("grpo", r)
        assert r["flops"] == values
        breakdown.update(values)
        visits += len(r["ids"])
        spent += sum(values.values())
        assert r["cumulative_stage_flops"] == spent
    assert (
        expected() == 0
        and spent == recipe["stage_flops"]
        and visits / COUNT == recipe["epochs"]
    )
    return {
        "sft_flops": prefix,
        "grpo_flops": spent,
        "grpo_costs": dict(breakdown),
        "total_flops": prefix + spent,
        "share": prefix / (prefix + spent),
        "deviation": (prefix + spent) / BUDGET - 1,
        "matched": compute.matched(prefix + spent, N),
    }


def check_group(iterator, step, k, ref):
    four = list(islice(iterator, 4))
    assert len(four) == 4
    for x in four:
        assert x["id"] == k and x["step"] == step and "prediction" not in x
        ds = k.split(":")[0]
        normalized = clean_run.naming.clean_text(ds, x["text"])
        assert binary_reward.check(ds, ref, normalized) == (x["reward"], x["reason"])
    return four


def audit(epoch, *, folder=None, initial_lr=None):
    data, refs, meta = clean_run.inputs()
    if folder is None:
        assert initial_lr is None
        folder, initial_lr = end(epoch), compute.LRS["grpo"]
    else:
        assert epoch in EPOCHS and initial_lr is not None
    config = read(folder / "recipe.json")
    exp = config["experiment"]
    assert config["seed"] == SEED and config["ad"] == str(start(epoch))
    assert config["mode"] == "grpo" and config["base"] == train.STUDENT
    assert config["batch"] == compute.BATCH_SIZE and config["lr"] == initial_lr
    assert (
        config["temperature"] == train.TEMP
        and config["group"] == 4
        and config["limit"] == train.LIMIT
    )
    assert (
        not config["teacher"]
        and exp["verdicts_used"] == 0
        and exp["reward"] == binary_reward.VERSION
    )
    assert (
        config["ids"] == meta["ids"]
        and exp["reference_sha256"] == meta["reference_sha256"]
    )
    digest = clean_names.digest(start(epoch) / ADAPTER)
    assert exp["prefix_sha256"] == digest and exp["prefix_flops"] == cost(epoch)
    rows = lines(folder / "train.jsonl")
    assert len(rows) == config["steps"]
    accounting = budget(epoch, rows, config)
    seen = [key for r in rows for key in r["ids"]]
    for i, off in enumerate(range(0, len(seen), COUNT)):
        order = [x["id"] for x in train.balanced_epoch(data, SEED, i)]
        part = seen[off : off + COUNT]
        assert order[: len(part)] == part
    raw = lines(folder / "samples.jsonl")
    samples = iter(raw)
    previous = None
    groups = []
    rollout_costs = Counter()
    for step, r in enumerate(rows):
        assert r["step"] == step + 1 and r["teacher_tokens"] == 0
        totals = Counter()
        for k in r["ids"]:
            four = check_group(samples, step, k, refs[k])
            hits = sum(x["reward"] for x in four)
            mixed = 0 < hits < 4
            category = "mixed" if mixed else "all_pass" if hits else "all_fail"
            groups.append((k, hits))
            totals["reward_sum"] += hits
            totals["variable_groups"] += mixed
            for x in four:
                totals["input_tokens"] += x["prompt_tokens"]
                totals["tokens"] += x["response_tokens"]
                rollout_costs[category] += flops.STUDENT.forward(
                    x["prompt_tokens"] + x["response_tokens"] - 1, x["response_tokens"]
                )
                if mixed:
                    totals["mixed_positions"] += (
                        x["prompt_tokens"] + x["response_tokens"] - 1
                    )
                    totals["mixed_responses"] += x["response_tokens"]
        for key in (
            "mixed_positions",
            "mixed_responses",
            "variable_groups",
            "reward_sum",
            "input_tokens",
            "tokens",
        ):
            assert totals[key] == r[key], (step, key)
        updated = totals["variable_groups"] > 0
        assert r["updates"] == 2 * int(updated)
        chk = clean_names.digest(folder / f"step{step + 1:04d}" / ADAPTER)
        if previous is not None:
            assert (chk != previous) == updated
        if updated:
            assert math.isfinite(r["grad"]) and r["grad"] > 0
        previous = chk
    assert next(samples, None) is None and previous == clean_names.digest(
        folder / ADAPTER
    )
    assert sum(rollout_costs.values()) == accounting["grpo_costs"]["rollout"]
    if epoch == 3 and folder == end(3):
        assert previous == read(VERIFIED / "weights.json")["binary_grpo"]["sha256"]
    else:
        ev = folder.parent / "evaluation.json"
        if ev.exists():
            v = read(ev)
            assert v["active"] and v["adapter"] == previous and v["prefix"] == digest
            for stage in ["final", "prefix"]:
                path = (
                    folder.parent / "final.jsonl"
                    if stage == "final"
                    else output(epoch, stage)
                )
                assert clean_names.digest(path) == v["generations"][stage]
    return {
        **accounting,
        "rollout_costs": dict(rollout_costs),
        "zero_advantage_flops": rollout_costs["all_pass"] + rollout_costs["all_fail"],
        "epoch": epoch,
        "prefix_sha256": digest,
        "adapter_sha256": previous,
        "batches": len(rows),
        "updates": sum(r["updates"] for r in rows),
        "reasons": dict(Counter(x["reason"] for x in raw)),
        "groups": summarize(groups),
        "first_batch": summarize(groups[: compute.BATCH_SIZE]),
        "visits": groups,
    }


def record(epoch):
    result = audit(epoch)
    compute.save(ROOT / f"e{epoch}" / "audit.json", result)
    print(epoch, result["total_flops"], result["matched"], result["groups"]["all"])
    return result


def verify_all():
    preflight()
    assert (ROOT / "finished.json").exists()
    all_rows = [record(e) for e in EPOCHS]
    control = read(clean_run.SFT / "audit.json")
    assert clean_names.digest(clean_run.SFT / ADAPTER) == control["adapter_sha256"]
    assert (
        control["flops"] == read(VERIFIED / "training.json")["continued_sft"]["flops"]
    )
    assert all(r["matched"] for r in [*all_rows, control])
    length = min(len(r["visits"]) for r in all_rows)
    common = [x[0] for x in all_rows[0]["visits"][:length]]
    for r in all_rows:
        assert [x[0] for x in r["visits"][:length]] == common
        r["common_prompts"] = summarize(r["visits"][:length])
        del r["visits"]
    compute.save(
        ROOT / "training.json",
        {"grpo": all_rows, "continued_sft": control, "common_prompts": common},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("epoch", nargs="?", type=int, choices=EPOCHS)
    args = p.parse_args()
    if args.epoch:
        record(args.epoch)
    else:
        verify_all()
