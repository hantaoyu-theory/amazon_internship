"""Shift the switch from supervised updates to binary GRPO on a single saved SFT path."""

import argparse
import time

import torch
import z3

from . import binary_reward, clean_names, clean_run, compute, flops, train
from .binary_grpo import BUDGET, COUNT, SEED, N, lines, read
from .run_regimes import exclusive

ROOT = clean_run.ROOT / "sweep"
NEW = (1, 2, 4, 5, 6)
EPOCHS = tuple(range(1, 7))
ADAPTER = "adapter_model.safetensors"
VERIFIED = clean_run.ROOT / "verification"


def start(epoch):
    if epoch not in EPOCHS:
        raise ValueError(epoch)
    if epoch < 3:
        return clean_run.INITIAL / f"step{epoch * 32:04d}"
    if epoch == 3:
        return clean_run.INITIAL
    return clean_run.SFT / f"step{(epoch - 3) * 8:04d}"


def end(epoch):
    return clean_run.MODEL if epoch == 3 else ROOT / f"e{epoch}" / "grpo"


def cost(epoch):
    base = lines(clean_run.INITIAL / "train.jsonl")[: min(epoch, 3) * 32]
    extra = lines(clean_run.SFT / "train.jsonl")[: max(epoch - 3, 0) * 8]
    rows = base + extra
    assert sum(row["prompts"] for row in rows) == COUNT * epoch
    return sum(sum(flops.estimate("warm", row).values()) for row in rows)


def preflight():
    data, refs, meta = clean_run.inputs()
    design = read(clean_run.ROOT / "design.json")
    assert meta == design["training"] and design["target_flops"] == BUDGET
    assert len(data) == len(refs) == COUNT == 192
    assert not set(refs).intersection(design["dev_ids"])
    assert len(set(design["dev_ids"])) == 96
    assert not any("y" in x for x in data)
    weights = read(VERIFIED / "weights.json")
    for key in ("initial", "continued_sft", "binary_grpo"):
        assert (
            clean_names.digest(clean_run.ROOT / key / ADAPTER) == weights[key]["sha256"]
        )
        tag = key if key == "initial" else key + "_active"
        assert (
            clean_names.digest(VERIFIED / (tag + ".jsonl"))
            == weights["output_sha256"][tag]
        )
    plan = {}
    for e in EPOCHS:
        parent = start(e)
        c = read(parent / "recipe.json")
        assert c["ids"] == list(refs) and c["seed"] == SEED and not c["teacher"]
        assert c["experiment"]["reference_sha256"] == meta["reference_sha256"]
        assert c["mode"] == ("warm" if e <= 3 else "sft")
        assert c["ad"] == ("" if e <= 3 else str(clean_run.INITIAL))
        assert c["epochs"] == (e if e <= 3 else e - 3)
        spent = cost(e)
        assert spent == cost(1) * e < BUDGET
        plan[str(e)] = {
            "prefix": str(parent),
            "prefix_sha256": clean_names.digest(parent / ADAPTER),
            "prefix_flops": spent,
            "remaining_flops": BUDGET - spent,
            "grpo": str(end(e)),
            "reuse": e == 3,
        }
    spec = {
        "design": design,
        "plans": plan,
        "total_flops": BUDGET,
        "sft_only": str(clean_run.SFT),
        "seed": SEED,
        "final_adapter": "active",
        "grpo_lr": compute.LRS["grpo"],
        "group": train.GROUP,
        "temperature": train.TEMP,
    }
    path = ROOT / "design.json"
    if path.exists():
        assert spec == read(path)
    else:
        compute.save(path, spec)
    print(
        "Fixed 192 IDs, 96 development IDs. SFT shares",
        [round(cost(e) * 100 / BUDGET, 3) for e in EPOCHS],
        flush=True,
    )


def job(e):
    if e not in NEW:
        raise ValueError(e)
    data, refs, meta = clean_run.inputs()
    spec = read(ROOT / "design.json")
    assert meta == spec["design"]["training"]
    row = spec["plans"][str(e)]
    assert row["prefix_sha256"] == clean_names.digest(start(e) / ADAPTER)
    assert row["prefix_flops"] == cost(e)
    for x in data:
        assert x.pop("reference") == refs[x["id"]] and "y" not in x
    meta.update(
        arm="sft_grpo_clean",
        switch_epoch=e,
        prefix_flops=row["prefix_flops"],
        prefix_sha256=row["prefix_sha256"],
        target_flops=BUDGET,
        budget_unit="flops",
        reward=binary_reward.VERSION,
        z3=z3.get_version_string(),
    )
    return data, meta, clean_run.CleanRecorder(refs, end(e))


def fit(e):
    data, meta, observer = job(e)
    if end(e).exists():
        raise FileExistsError(end(e))
    train.fit(
        "grpo",
        N,
        SEED,
        end(e),
        str(start(e)),
        compute.LRS["grpo"],
        data=data,
        metadata=meta,
        observer=observer,
        batch_size=compute.BATCH_SIZE,
        flop_budget=BUDGET - meta["prefix_flops"],
        already_covered=True,
    )


def output(e, stage):
    if e == 3:
        return VERIFIED / (
            "initial.jsonl" if stage == "prefix" else "binary_grpo_active.jsonl"
        )
    return ROOT / f"e{e}" / (stage + ".jsonl")


@torch.no_grad()
def evaluate(e):
    from . import verify_clean_models as verify

    assert e in NEW
    data, meta, _ = job(e)
    recipe = read(end(e) / "recipe.json")
    assert recipe["ad"] == str(start(e)) and recipe["experiment"] == meta
    assert recipe["ids"] == [r["id"] for r in data]
    prompts = verify.data()
    prefix, tok = train.load(train.STUDENT, str(start(e)))
    for stage in ("final", "prefix"):
        path = output(e, stage)
        if path.exists():
            assert [x["id"] for x in lines(path)] == [x["id"] for x in prompts]
            continue
        net = verify.active(prefix, end(e).resolve()) if stage == "final" else prefix
        verify.decode(net, tok, prompts, stage, destination=path)
        del net
        assert [x["id"] for x in lines(path)] == [x["id"] for x in prompts]
    compute.save(
        end(e).parent / "evaluation.json",
        {
            "prefix": meta["prefix_sha256"],
            "adapter": clean_names.digest(end(e) / ADAPTER),
            "active": True,
            "generations": {
                s: clean_names.digest(output(e, s)) for s in ("prefix", "final")
            },
        },
    )


def run():
    with exclusive(SEED, False) as (check, invoke):
        preflight()
        for e in NEW:
            check()
            if not (end(e) / "recipe.json").exists():
                invoke("supervision.clean_sweep", "fit", e)
            if not (end(e).parent / "evaluation.json").exists():
                invoke("supervision.clean_sweep", "evaluate", e)
            compute.save(
                ROOT / f"e{e}" / "finished.json", {"epoch": e, "finished": time.time()}
            )
        compute.save(
            ROOT / "finished.json",
            {"trained": list(NEW), "reused": ["e3", "continued_sft"], "split": "dev"},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "fit", "preflight", "evaluate"))
    parser.add_argument("epoch", type=int, choices=NEW, nargs="?")
    parser.add_argument("--seed", type=int, choices=[SEED], default=SEED)
    args = parser.parse_args()
    if args.action == "run":
        run()
    elif args.action == "preflight":
        preflight()
    elif args.epoch is None:
        parser.error("missing switch epoch")
    elif args.action == "fit":
        fit(args.epoch)
    else:
        evaluate(args.epoch)
