"""Two matched continuations from a fresh three-epoch SFT prefix on cleaned labels."""

import argparse
import hashlib
import json
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import torch
import z3

from . import (
    benchmark,
    binary_grpo,
    binary_reward,
    clean_names,
    compute,
    naming,
    regimes,
    train,
)
from .binary_grpo import BUDGET, COUNT, SEED, N, lines, read
from .run_regimes import exclusive

ROOT = Path("runs/clean192/s73")
INITIAL = ROOT / "initial"
SFT = ROOT / "continued_sft"
MODEL = ROOT / "binary_grpo"
FOLDERS = {"initial": INITIAL, "sft": SFT, "grpo": MODEL}


@contextmanager
def cleaned():
    orig = benchmark.ROOT
    benchmark.ROOT = clean_names.CLEAN
    try:
        yield
    finally:
        benchmark.ROOT = orig


def inputs():
    info = clean_names.verify()
    with cleaned():
        _, _, data, meta = regimes.prepare("sft", N, SEED)
    ids = [r["id"] for r in data]
    assert ids == read(compute.work(SEED) / "paired_budgets.json")[str(N)]
    assert len(set(ids)) == len({x["world"] for x in data}) == COUNT
    assert meta["fol_used"] == COUNT and meta["verdicts_used"] == 0
    assert all("y" not in x and "reference" in x for x in data)
    assert not set(ids).intersection(read(Path("supervision/test_ids.json")))
    assert all(
        naming.clean_text(r["dataset"], r["reference"]) == r["reference"] for r in data
    )
    refs = {r["id"]: r["reference"] for r in data}
    meta.update(
        bank=info["version"],
        rules=info["rules"],
        reference_sha256=hashlib.sha256(
            json.dumps(refs, sort_keys=True).encode()
        ).hexdigest(),
    )
    return data, refs, meta


class CleanRecorder(binary_grpo.Recorder):
    def binary_fol(self, row, text):
        ds = row["dataset"]
        return binary_reward.check(
            ds, self.refs[row["id"]], naming.clean_text(ds, text)
        )


class EpochSaver:
    def example(self, *args):
        pass

    def batch(self, net, opt, pack, report, recipe):
        step = report["step"]
        if step * train.BATCH % COUNT or step == recipe["steps"]:
            return
        path = INITIAL / f"step{step:04d}"
        with torch.random.fork_rng(devices=[0]):
            net.save_pretrained(path)
        compute.save(
            path / "recipe.json",
            dict(
                recipe,
                steps=step,
                epochs=step * train.BATCH // COUNT,
                intermediate=True,
            ),
        )


def preflight():
    data, refs, meta = inputs()
    original = regimes.prepare("sft", N, SEED)[2]
    changes = Counter()
    grade = CleanRecorder(refs, MODEL).binary_fol
    for old, new in zip(original, data, strict=True):
        ds = new["dataset"]
        clean = old.pop("reference")
        assert old == {k: v for k, v in new.items() if k != "reference"}
        assert naming.clean_text(ds, clean) == new["reference"]
        assert grade(new, clean)[0] == grade(new, new["reference"])[0] == 1
        changes[ds] += int(new["reference"] != clean)
    dev = [
        x["id"]
        for ds in benchmark.SETS
        for x in benchmark.dataset(ds, "dev", 32, "prompt")
    ]
    assert len(set(dev)) == 96 and set(dev).isdisjoint(meta["ids"])
    design = {
        "training": meta,
        "dev_ids": dev,
        "target_flops": BUDGET,
        "changed": dict(changes),
        "reward": binary_reward.VERSION,
        "nominal_arms": ["sft", "grpo"],
    }
    path = ROOT / "design.json"
    if path.exists():
        assert read(path) == design
    else:
        compute.save(path, design)
    print("Frozen 192 training IDs. Changed FOL counts", dict(changes), flush=True)


def prefix():
    recipe = read(INITIAL / "recipe.json")
    meta = read(ROOT / "design.json")["training"]
    assert recipe["experiment"] == meta and recipe["ids"] == meta["ids"]
    assert (
        recipe["seed"] == SEED and recipe["base"] == train.STUDENT and not recipe["ad"]
    )
    assert recipe["mode"] == "warm" and recipe["lr"] == 1.6e-4 and recipe["epochs"] == 3
    assert (
        recipe["batch"] == train.BATCH and recipe["steps"] == 3 * COUNT // train.BATCH
    )
    log = lines(INITIAL / "train.jsonl")
    assert len(log) == recipe["steps"] and sum(r["prompts"] for r in log) == COUNT * 3
    amount = compute.prefix_flops(INITIAL)
    assert 0 < amount < BUDGET
    return amount, clean_names.digest(INITIAL / "adapter_model.safetensors")


def job(arm):
    data, refs, meta = inputs()
    assert meta == read(ROOT / "design.json")["training"]
    if arm == "initial":
        return data, meta, EpochSaver()
    spent, digest = prefix()
    meta.update(
        target_flops=BUDGET,
        budget_unit="flops",
        prefix_flops=spent,
        prefix_sha256=digest,
    )
    if arm == "grpo":
        for x in data:
            x.pop("reference")
        meta.update(
            arm="sft_grpo_clean",
            reward=binary_reward.VERSION,
            z3=z3.get_version_string(),
        )
        observer = CleanRecorder(refs, MODEL)
    else:
        assert arm == "sft"
        observer = binary_grpo.Recorder({}, SFT)
    return data, meta, observer


def fit(arm):
    path = FOLDERS[arm]
    if path.exists():
        raise FileExistsError(f"Existing run in {path}")
    data, meta, observer = job(arm)
    if arm == "initial":
        train.fit(
            "warm",
            N,
            SEED,
            path,
            "",
            1.6e-4,
            data=data,
            metadata=meta,
            observer=observer,
        )
        prefix()
    else:
        train.fit(
            arm,
            N,
            SEED,
            path,
            str(INITIAL),
            compute.LRS[arm],
            data=data,
            metadata=meta,
            batch_size=compute.BATCH_SIZE,
            flop_budget=BUDGET - meta["prefix_flops"],
            observer=observer,
        )


def audit(arm):
    data, meta, observer = job(arm)
    path = FOLDERS[arm]
    recipe = read(path / "recipe.json")
    assert recipe["experiment"] == meta and recipe["ids"] == meta["ids"]
    assert not recipe["teacher"] and meta["verdicts_used"] == 0
    if arm == "initial":
        amount, digest = prefix()
        out = {
            "flops": amount,
            "prefix_sha256": digest,
            "epochs": recipe["epochs"],
            "steps": recipe["steps"],
        }
    elif arm == "grpo":
        out = binary_grpo.audit_continuation(
            MODEL, INITIAL, data, meta, observer.binary_fol
        )
    else:
        log = lines(SFT / "train.jsonl")
        assert recipe["steps"] == len(log)
        assert (
            recipe["ad"] == str(INITIAL)
            and recipe["mode"] == "sft"
            and recipe["group"] == 1
        )
        assert (
            recipe["lr"] == compute.LRS["sft"] and recipe["batch"] == compute.BATCH_SIZE
        )
        assert recipe["seed"] == SEED and recipe["base"] == train.STUDENT
        assert all(
            (SFT / f"step{row['step']:04d}" / "adapter_model.safetensors").exists()
            for row in log
        )
        seen = [k for row in log for k in row["ids"]]
        assert set(seen) == set(meta["ids"]) and len(seen) / COUNT == recipe["epochs"]
        for epoch, start in enumerate(range(0, len(seen), COUNT)):
            order = [x["id"] for x in train.balanced_epoch(data, SEED, epoch)]
            actual = seen[start : start + COUNT]
            assert actual == order[: len(actual)]
        out = compute.audit_flops(N, recipe, log, recipe["ad"])
        out.update(
            matched=compute.matched(out["flops"], N),
            visits=len(seen),
            unique=len(set(seen)),
            steps=len(log),
            updates=sum(r["updates"] for r in log),
            prefix_sha256=meta["prefix_sha256"],
        )
    out["adapter_sha256"] = clean_names.digest(path / "adapter_model.safetensors")
    compute.save(path / "audit.json", out)
    print(arm, out, flush=True)


def run():
    with exclusive(SEED, False) as (check, invoke):
        preflight()
        for arm in ("initial", "sft", "grpo"):
            check()
            path = FOLDERS[arm]
            if not (path / "recipe.json").exists():
                invoke("supervision.clean_run", "fit", arm)
            audit(arm)
        for arm in ("sft", "grpo"):
            check()
            if not (FOLDERS[arm] / "dev.metrics.json").exists():
                invoke("supervision.clean_run", "score", arm)
        compute.save(
            ROOT / "finished.json",
            {"seed": SEED, "arms": ["sft", "grpo"], "split": "dev"},
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("run", "preflight", "fit", "audit", "score"))
    p.add_argument("arm", nargs="?", choices=tuple(FOLDERS))
    p.add_argument("--seed", type=int, choices=[SEED], default=SEED)
    args = p.parse_args()
    if args.action == "run":
        run()
    elif args.action == "preflight":
        preflight()
    elif args.arm is None:
        p.error("Please specify an arm")
    elif args.action == "score":
        if args.arm not in ("sft", "grpo"):
            p.error("Only the matched endpoints are scored")
        with cleaned():
            train.evaluate(FOLDERS[args.arm], "dev", 32, layout="schema")
    else:
        {"audit": audit, "fit": fit}[args.action](args.arm)
