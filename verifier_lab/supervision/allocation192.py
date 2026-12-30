"""Allocate 192 complete translations to supervised targets or to GRPO feedback."""

import argparse
import hashlib
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import torch

from . import compute, regimes, train
from .benchmark import SETS, dataset, outcome
from .gold_reward import VERDICTS, score
from .run_regimes import exclusive

ROOT = Path("runs/allocate192/s73")
SEED = 73
N = 64
TOTAL = N * len(SETS)
BUDGET = compute.target(N)
SPLITS = (96, 48, 144)
REUSE = TOTAL
REWARDS = ("gold", "verdict")


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def bank():
    _, _, data, _ = regimes.prepare("sft", N, SEED)
    ids = [x["id"] for x in data]
    assert ids == read(compute.work(SEED) / "paired_budgets.json")[str(N)]
    assert len(set(ids)) == len({r["world"] for r in data}) == TOTAL
    assert all("y" not in x for x in data)
    dev = [x["id"] for ds in SETS for x in dataset(ds, "dev", 32, "prompt")]
    assert len(set(dev)) == 96 and set(ids).isdisjoint(dev)
    assert set(ids).isdisjoint(read(Path("supervision/test_ids.json")))
    labels = {x["id"]: outcome(x["dataset"], x["reference"]) for x in data}
    assert set(labels.values()) <= set(VERDICTS)
    assert labels == {r["id"]: r["y"] for r in regimes.prepare("grpo", N, SEED)[2]}
    design = {
        "seed": SEED,
        "target_flops": BUDGET,
        "ids": ids,
        "dev_ids": dev,
        "sft_presentations": 3 * TOTAL,
        "reference_sha256": hashlib.sha256(
            json.dumps(data, sort_keys=True).encode()
        ).hexdigest(),
        "splits": {
            str(k): {"sft": ids[:k], "grpo": ids[k:] or ids} for k in (*SPLITS, REUSE)
        },
    }
    file = ROOT / "design.json"
    if file.exists():
        if read(file) != design:
            raise ValueError("Changed experiment inputs")
    else:
        compute.save(file, design)
    return data, labels, design


def split(k):
    if k not in (*SPLITS, REUSE):
        raise ValueError(k)
    rows, labels, _ = bank()
    sft = [dict(x) for x in rows[:k]]
    grpo = []
    refs = {}
    for x in rows[k:] or rows:
        example = dict(x)
        refs[x["id"]] = example.pop("reference")
        example["y"] = labels[x["id"]]
        grpo.append(example)
    assert all("reference" not in x for x in grpo)
    assert all("y" not in x for x in sft)
    for part in (grpo, sft):
        assert all(
            sum(x["dataset"] == ds for x in part) == len(part) // 3 for ds in SETS
        )
    return sft, grpo, refs


def folder(k, arm):
    if k == REUSE:
        if arm == "warm":
            return regimes.path(SEED, N, "sft")
        if arm in ("sft", "verdict"):
            return compute.path(SEED, N, "sft" if arm == "sft" else "sft_grpo")
    return ROOT / f"sft{k}" / arm


def prefix(k):
    path = folder(k, "warm")
    recipe = read(path / "recipe.json")
    assert recipe["ids"] == recipe["experiment"]["ids"] == bank()[2]["ids"][:k]
    assert (
        recipe["seed"] == SEED and recipe["base"] == train.STUDENT and not recipe["ad"]
    )
    assert recipe["mode"] == "warm" and recipe["lr"] == 1.6e-4
    assert recipe["epochs"] * k == TOTAL * 3 and recipe["batch"] == train.BATCH
    assert (
        recipe["experiment"]["fol_used"] == k
        and not recipe["experiment"]["verdicts_used"]
    )
    log = lines(path / "train.jsonl")
    assert (
        len(log) == recipe["steps"] == TOTAL * 3 // train.BATCH
        and sum(r["prompts"] for r in log) == TOTAL * 3
    )
    cost = compute.prefix_flops(path)
    assert 0 < cost < BUDGET
    return str(path), cost, fingerprint(path / "adapter_model.safetensors")


class Recorder:
    rollout = staticmethod(train.generate)

    def __init__(self, root, references):
        self.root = root
        self.references = references
        self.visits = 0
        if not references:
            self.grade = None

    def grade(self, batch, texts, preds):
        return [
            score(r["dataset"], self.references[r["id"]], r["y"], text, pred)
            for r, text, pred in zip(batch, texts, preds, strict=True)
        ]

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


def job(k, arm):
    assert arm in REWARDS
    sft, data, refs = split(k)
    parent, cost, digest = prefix(k)
    meta = {
        "arm": "sft_grpo",
        "reward": arm,
        "input_format": "schema",
        "ids": [x["id"] for x in data],
        "sft_ids": [x["id"] for x in sft],
        "budget_unit": "flops",
        "target_flops": BUDGET,
        "prefix_flops": cost,
        "prefix_sha256": digest,
        "unique_questions": TOTAL,
        "fol_used": TOTAL if arm == "gold" else k,
        "verdicts_used": len(data),
        "verdict_source": "execution of reference",
        "retained_by_dataset": dict(Counter(r["dataset"] for r in data)),
    }
    return parent, data, meta, refs if arm == "gold" else {}


def fit(k, arm):
    root = folder(k, arm)
    if (root / "recipe.json").exists():
        return
    if root.exists() or (k == REUSE and arm != "gold"):
        raise FileExistsError(f"Check partial or historical run at {root}")
    if arm == "warm":
        data = split(k)[0]
        _, _, _, meta = regimes.prepare("sft", k // 3, SEED)
        assert meta["ids"] == [x["id"] for x in data]
        train.fit(
            "warm",
            k // 3,
            SEED,
            root,
            "",
            1.6e-4,
            data=data,
            metadata=meta,
            passes=3 * TOTAL // k,
        )
        prefix(k)
        return
    parent, data, meta, refs = job(k, arm)
    train.fit(
        "grpo",
        len(data) // 3,
        SEED,
        root,
        parent,
        compute.LRS["grpo"],
        data=data,
        metadata=meta,
        batch_size=compute.BATCH_SIZE,
        flop_budget=BUDGET - meta["prefix_flops"],
        observer=Recorder(root, refs),
        already_covered=k == REUSE,
    )


def run():
    with exclusive(SEED, False) as (check, invoke):
        for k in (REUSE, *SPLITS):
            check()
            if not (folder(k, "warm") / "recipe.json").exists():
                invoke("supervision.allocation192", "fit", k, "warm")
            for arm in REWARDS:
                check()
                root = folder(k, arm)
                if not (root / "recipe.json").exists():
                    invoke("supervision.allocation192", "fit", k, arm)
                if not (root / "dev.metrics.json").exists():
                    invoke("supervision.allocation192", "score", k, arm)
                invoke("supervision.allocation192", "report")
        compute.save(ROOT / "finished.json", {"seed": SEED, "stage": "development"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "report", "fit", "score"))
    parser.add_argument("k", type=int, choices=(*SPLITS, REUSE), nargs="?")
    parser.add_argument("arm", choices=("warm", *REWARDS), nargs="?")
    parser.add_argument("--seed", type=int, choices=[SEED], default=SEED)
    args = parser.parse_args()
    if args.action == "run":
        run()
    elif args.action == "report":
        from .allocation_report import report

        report()
    elif args.k is None or args.arm is None:
        parser.error("Choose an SFT size and reward")
    elif args.action == "fit":
        fit(args.k, args.arm)
    elif args.arm in REWARDS:
        from .allocation_report import audit

        audit(args.k, args.arm)
        root = folder(args.k, args.arm)
        if not (root / "dev.metrics.json").exists():
            train.evaluate(root, "dev", 32, layout="schema")
    else:
        parser.error("Only GRPO continuations receive a new score")
