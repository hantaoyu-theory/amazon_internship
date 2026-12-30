"""Restart each SFT checkpoint for a matched GRPO run using only source verdicts."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch

from . import alloc_lr as gold
from . import binary_grpo, clean_run, compute, regimes, train
from . import clean_sweep as sw
from . import verify_clean_models as weights
from .run_regimes import exclusive

RATE = gold.RATE
ROOT = sw.ROOT / ("verdict_" + RATE)
REWARD = "raw-solver-exact-verdict-v1"
EPOCHS = sw.EPOCHS


def directory(e):
    if e not in EPOCHS:
        raise ValueError(e)
    return ROOT / f"e{e}"


def model(e):
    return directory(e) / "grpo"


class Recorder(binary_grpo.Recorder):
    """Use train.update's built-in verdict comparison and only inherit checkpointing."""

    binary_fol = None


def inputs():
    with clean_run.cleaned():
        mode, parent, data, meta = regimes.prepare("grpo", sw.N, sw.SEED)
    assert mode == "grpo" and not parent
    assert meta["fol_used"] == 0 and meta["verdicts_used"] == sw.COUNT
    assert all(
        set(r) == {"id", "dataset", "layout", "world", "context", "statement", "y"}
        for r in data
    )
    assert all(
        r["layout"] == "schema" and r["y"] in ("True", "False", "Unknown") for r in data
    )
    assert Counter(r["y"] for r in data) == {"True": 72, "False": 74, "Unknown": 46}
    assert all(r["id"] == k for k, r in zip(meta["ids"], data, strict=True))
    assert meta["ids"] == sw.read(sw.clean_run.ROOT / "design.json")["training"]["ids"]
    meta.update(
        arm="clean192_sft_grpo_verdict",
        reward=REWARD,
        inputs_sha256=hashlib.sha256(
            json.dumps(data, sort_keys=True).encode()
        ).hexdigest(),
        target_flops=sw.BUDGET,
        budget_unit="flops",
        sft_gold_questions=sw.COUNT,
    )
    return data, meta


def config(e):
    data, meta = inputs()
    parent = sw.start(e)
    prior = sw.read(gold.model(e) / "recipe.json")
    assert prior["ad"] == str(parent) and prior["seed"] == sw.SEED
    assert prior["ids"] == meta["ids"] and prior["lr"] == float(RATE)
    assert prior["stage_target_flops"] == sw.BUDGET - sw.cost(e)
    meta.update(
        switch_epoch=e,
        prefix_sha256=weights.sha(parent / sw.ADAPTER),
        prefix_flops=sw.cost(e),
    )
    assert prior["experiment"]["prefix_sha256"] == meta["prefix_sha256"]
    return data, meta, Recorder({}, model(e))


def preflight():
    g = sw.read(gold.ROOT / "design.json")
    assert (
        g["rate"] == float(RATE) and g["target"] == sw.BUDGET and g["seed"] == sw.SEED
    )
    dev = weights.data()
    assert [r["id"] for r in dev] == g["dev"]
    data, meta = inputs()
    for k in ("id", "world", "context"):
        assert {r[k] for r in data}.isdisjoint(r[k] for r in dev)
    assert not set(meta["ids"]).intersection(sw.read(Path("supervision/test_ids.json")))
    for e in EPOCHS:
        row = g["epochs"][str(e)]
        assert row["sft"] == str(sw.start(e)) and row["sft_sha256"] == weights.sha(
            sw.start(e) / sw.ADAPTER
        )
        assert row["sft_flops"] == sw.cost(e) and row[
            "grpo_flops_target"
        ] == sw.BUDGET - sw.cost(e)
        assert row["sft_dev_sha256"] == weights.sha(sw.output(e, "prefix"))
        assert sw.read(gold.model(e) / "recipe.json")["ids"] == meta["ids"]
    dest = ROOT / "design.json"
    spec = {
        **g,
        "training": meta,
        "new": list(EPOCHS),
        "comparator": str(gold.ROOT),
        "epochs": {
            str(e): {
                **g["epochs"][str(e)],
                "gold_grpo": str(gold.model(e)),
                "grpo": str(model(e)),
            }
            for e in EPOCHS
        },
    }
    if dest.exists():
        assert sw.read(dest) == spec
    else:
        compute.save(dest, spec)
    print(
        "Verified six matched starts, 192 source verdicts, 96 disjoint development questions",
        flush=True,
    )


def validate(e):
    prior = sw.read(gold.model(e) / "recipe.json")
    r = sw.read(model(e) / "recipe.json")
    for k in (prior.keys() | r.keys()) - {
        "experiment",
        "steps",
        "epochs",
        "stage_flops",
    }:
        assert r[k] == prior[k], (e, k)
    assert r["experiment"] == config(e)[1] and r["teacher"] is None
    return r


def fit(e):
    if model(e).exists():
        raise FileExistsError(model(e))
    data, meta, observer = config(e)
    plan = sw.read(ROOT / "design.json")
    assert meta["inputs_sha256"] == plan["training"]["inputs_sha256"]
    assert observer.binary_fol is None and not hasattr(observer, "grade")
    train.fit(
        "grpo",
        sw.N,
        sw.SEED,
        model(e),
        str(sw.start(e)),
        float(RATE),
        data=data,
        metadata=meta,
        observer=observer,
        batch_size=compute.BATCH_SIZE,
        flop_budget=sw.BUDGET - sw.cost(e),
        already_covered=e != 3,
    )
    validate(e)


@torch.inference_mode()
def evaluate(e):
    recipe = validate(e)
    prefix, tok = train.load(train.STUDENT, recipe["ad"])
    net = weights.active(prefix, model(e).resolve()).requires_grad_(False).eval()
    prompts = weights.data()
    plan = sw.read(ROOT / "design.json")
    assert [r["id"] for r in prompts] == plan["dev"]
    dest = directory(e) / "final.jsonl"
    weights.decode(net, tok, prompts, f"e{e}", destination=dest)
    assert [r["id"] for r in sw.lines(dest)] == plan["dev"]
    sha = weights.sha(sw.output(e, "prefix"))
    assert sha == plan["epochs"][str(e)]["sft_dev_sha256"]
    compute.save(
        directory(e) / "evaluation.json",
        {
            "prefix": recipe["experiment"]["prefix_sha256"],
            "adapter": weights.sha(model(e) / sw.ADAPTER),
            "active": True,
            "generations": {"prefix": sha, "final": weights.sha(dest)},
        },
    )


def run():
    with exclusive(sw.SEED, False) as (check, invoke):
        preflight()
        for e in EPOCHS:
            check()
            if not (model(e) / "recipe.json").exists():
                invoke("supervision.verdict_alloc", "fit", e)
            validate(e)
            if not (directory(e) / "evaluation.json").exists():
                invoke("supervision.verdict_alloc", "evaluate", e)
            print("Finished verdict GRPO after", e, "SFT epochs", flush=True)
        compute.save(
            ROOT / "finished.json",
            {"trained": list(EPOCHS), "reused": ["continued_sft"], "split": "dev"},
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["run", "preflight", "fit", "evaluate"])
    p.add_argument("epoch", type=int, choices=EPOCHS, nargs="?")
    p.add_argument("--seed", type=int, choices=[sw.SEED], default=sw.SEED)
    args = p.parse_args()
    if args.action in ("run", "preflight"):
        {"run": run, "preflight": preflight}[args.action]()
    elif args.epoch is None:
        p.error("missing epoch")
    else:
        {"fit": fit, "evaluate": evaluate}[args.action](args.epoch)
