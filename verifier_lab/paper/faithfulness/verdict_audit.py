"""Replay raw solver rewards after training. Check the alternative FOL reward offline."""

import math
from collections import Counter
from functools import cache

from supervision import benchmark, binary_reward, compute, naming, sweep_audit, train
from supervision import clean_sweep as sw
from supervision import verdict_alloc as run
from supervision import verify_clean_models as weights

from . import verify_clean as verify
from .binary import export_csv

LABELS = ("True", "False", "Unknown")
ROOT = run.ROOT


def compare_initial(raw, prior):
    assert min(len(raw), len(prior)) >= 96
    for a, b in zip(raw[:96], prior[:96], strict=True):
        for k in ("id", "step", "prompt_tokens", "response_tokens", "text"):
            assert a[k] == b[k], (k, a["id"])
        assert a["step"] == 0


def four(records, k, step, label, grade):
    assert len(records) == train.GROUP == 4 and label in LABELS
    scored = []
    for x in records:
        assert x["id"] == k and x["step"] == step and "reward" not in x
        pred, hit, reason = grade(k, x["text"])
        assert pred == x["prediction"]
        scored.append((int(pred == label), hit, reason))
    return scored


def audit(e):
    recipe = run.validate(e)
    root = run.model(e)
    data, meta = run.inputs()
    labels = {r["id"]: r["y"] for r in data}
    assert recipe["experiment"]["inputs_sha256"] == meta["inputs_sha256"]
    assert (
        recipe["experiment"]["fol_used"] == 0
        and recipe["experiment"]["verdicts_used"] == 192
    )
    assert recipe["experiment"]["reward"] == run.REWARD
    steps = sw.lines(root / "train.jsonl")
    assert len(steps) == recipe["steps"]
    info = sweep_audit.budget(e, steps, recipe)
    raw = sw.lines(root / "samples.jsonl")
    prior = sw.lines(run.gold.model(e) / "samples.jsonl")
    compare_initial(raw, prior)
    bank = verify.source("train")
    assert bank.keys() == labels.keys()

    @cache
    def grade(k, text):
        ds = k.split(":")[0]
        pred = benchmark.outcome(ds, text)
        if pred in LABELS:
            ps, q = benchmark.decode(text)
            assert verify.z3_verify((ds, k, ps, [q], [pred])) == (ds, 1)
        clean = naming.clean_text(ds, text)
        hit, reason = binary_reward.check(ds, verify.fol(bank[k]), clean)
        if reason != "invalid":
            assert verify.independent(ds, bank[k], clean) == hit
        return pred, hit, reason

    order = []
    for j in range(1 + len(raw) // (sw.COUNT * 4)):
        order.extend(x["id"] for x in train.balanced_epoch(data, sw.SEED, j))
    pos = 0
    groups = []
    draws = []
    previous = None
    for step, r in enumerate(steps):
        assert r["step"] == step + 1 and r["teacher_tokens"] == 0
        sums = Counter()
        for k in r["ids"]:
            assert order[pos // 4] == k
            batch = raw[pos : pos + 4]
            scores = four(batch, k, step, labels[k], grade)
            hits = sum(z[0] for z in scores)
            groups.append((k, hits))
            mixed = 0 < hits < 4
            sums["variable_groups"] += int(mixed)
            for x, (v, h, why) in zip(batch, scores, strict=True):
                if step == 0:
                    assert (h, why) == (prior[pos]["reward"], prior[pos]["reason"])
                draws.append(
                    {
                        "epoch": e,
                        "batch": step + 1,
                        "visit": pos // 4 + 1,
                        "draw": pos % 4,
                        "id": k,
                        "dataset": k.split(":")[0],
                        "label": labels[k],
                        "prediction": x["prediction"],
                        "verdict_reward": v,
                        "gold_fol_reward": h,
                        "z3_reason": why,
                        "mixed_verdict_group": int(mixed),
                        "response_tokens": x["response_tokens"],
                    }
                )
                pos += 1
                sums["input_tokens"] += x["prompt_tokens"]
                sums["tokens"] += x["response_tokens"]
                sums["successes"] += v
                sums["valid"] += int(x["prediction"] in LABELS)
                if mixed:
                    sums["mixed_positions"] += (
                        x["prompt_tokens"] + x["response_tokens"] - 1
                    )
                    sums["mixed_responses"] += x["response_tokens"]
        for key in (
            "variable_groups",
            "successes",
            "valid",
            "input_tokens",
            "tokens",
            "mixed_positions",
            "mixed_responses",
        ):
            assert sums[key] == r[key], (step, key)
        updated = bool(sums["variable_groups"])
        assert r["updates"] == 2 * int(updated)
        if updated:
            assert math.isfinite(r["grad"]) and r["grad"] > 0
        checkpoint = weights.sha(root / f"step{step + 1:04d}" / sw.ADAPTER)
        if previous is not None:
            assert (checkpoint != previous) == updated
        previous = checkpoint
    assert pos == len(raw)
    ev = sw.read(root.parent / "evaluation.json")
    assert ev["adapter"] == previous == weights.sha(root / sw.ADAPTER) and ev["active"]
    assert (
        ev["prefix"]
        == recipe["experiment"]["prefix_sha256"]
        == weights.sha(sw.start(e) / sw.ADAPTER)
    )
    assert ev["generations"]["final"] == weights.sha(root.parent / "final.jsonl")
    assert ev["generations"]["prefix"] == weights.sha(sw.output(e, "prefix"))
    first_gold = [
        (k, sum(x["gold_fol_reward"] for x in draws[4 * j : 4 * j + 4]))
        for j, (k, _) in enumerate(groups[:24])
    ]
    info.update(
        epoch=e,
        adapter_sha256=previous,
        prefix_sha256=ev["prefix"],
        initial_lr=recipe["lr"],
        updates=sum(x["updates"] for x in steps),
        batches=len(steps),
        groups=sweep_audit.summarize(groups),
        initial_batch_matched=96,
        first_verdict=sweep_audit.summarize(groups[:24]),
        first_fol=sweep_audit.summarize(first_gold),
        valid=sum(r["valid"] for r in steps),
        z3_parseable=sum(r["z3_reason"] != "invalid" for r in draws),
        rewarded_failing_z3=sum(
            r["verdict_reward"] and not r["gold_fol_reward"] for r in draws
        ),
        matched_initial_pairs=dict(
            Counter(f"{r['verdict_reward']}_{r['gold_fol_reward']}" for r in draws[:96])
        ),
    )
    export_csv(ROOT / f"rollouts_e{e}.csv", draws)
    compute.save(ROOT / f"audit_{e}.json", info)
    print(
        e,
        info["groups"]["all"],
        info["updates"],
        "updates, deviation",
        round(100 * info["deviation"], 3),
        "%",
    )
    print(
        "first batch",
        info["matched_initial_pairs"],
        "mixed verdict / FOL",
        info["first_verdict"]["all"]["mixed"],
        info["first_fol"]["all"]["mixed"],
    )
    assert info["matched"]
