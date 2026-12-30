"""Fixed one-epoch start, binary Z3 GRPO, varying only the starting learning rate."""

import argparse
import time

import torch

from . import clean_run, compute, train
from . import clean_sweep as sw
from . import frozen_grpo as frozen
from . import verify_clean_models as weights
from .frozen_measures import prepare, teacher_scores
from .run_regimes import exclusive

ROOT = sw.ROOT / "e1" / "learning_rates"
BASE = "5e-6"
NEW = ("2e-5", "5e-5", "1e-4")
RATES = (BASE, *NEW)


def directory(tag):
    if tag not in RATES:
        raise ValueError(tag)
    return sw.end(1).parent if tag == BASE else ROOT / tag


def model(tag):
    return directory(tag) / "grpo"


def config(tag):
    data, meta, old = sw.job(1)
    assert not any("reference" in r or "y" in r for r in data)
    return data, meta, clean_run.CleanRecorder(old.refs, model(tag))


def validate(tag):
    r = sw.read(model(tag) / "recipe.json")
    ref = sw.read(model(BASE) / "recipe.json")
    for key in (
        "base",
        "teacher",
        "ad",
        "mode",
        "n",
        "seed",
        "batch",
        "temperature",
        "limit",
        "group",
        "ids",
        "stage_target_flops",
        "estimator",
        "min_visits",
        "experiment",
    ):
        assert r[key] == ref[key], key
    assert r["lr"] == float(tag) and r["ad"] == str(sw.start(1))
    assert r["experiment"]["prefix_sha256"] == frozen.checkpoint_ids()["prefix"]
    return r


def preflight():
    sw.preflight()
    ids = frozen.checkpoint_ids()
    recipe = validate(BASE)
    data, meta, _ = config(BASE)
    assert recipe["experiment"] == meta and [r["id"] for r in data] == recipe["ids"]
    assert recipe["stage_target_flops"] == sw.BUDGET - sw.cost(1)
    assert float(BASE) == compute.LRS["grpo"] and sw.SEED == 73
    design = {
        "baseline": BASE,
        "new": list(NEW),
        "start": str(sw.start(1)),
        "weights": ids,
        "total_target": sw.BUDGET,
        "sft_flops": sw.cost(1),
        "recipe": recipe,
        "frozen_schedule": weights.sha(frozen.ROOT / "design.json"),
        "dev_ids": [r["id"] for r in weights.data()],
    }
    p = ROOT / "design.json"
    if p.exists():
        assert sw.read(p) == design
    else:
        compute.save(p, design)
    print("Starting LR comparison", RATES, "prefix", ids["prefix"], flush=True)


def fit(tag):
    assert tag in NEW
    if model(tag).exists():
        raise FileExistsError(model(tag))
    data, meta, observer = config(tag)
    assert meta == sw.read(ROOT / "design.json")["recipe"]["experiment"]
    train.fit(
        "grpo",
        sw.N,
        sw.SEED,
        model(tag),
        str(sw.start(1)),
        float(tag),
        data=data,
        metadata=meta,
        observer=observer,
        batch_size=compute.BATCH_SIZE,
        flop_budget=sw.BUDGET - sw.cost(1),
        already_covered=True,
    )
    validate(tag)


def load(tag):
    r = validate(tag)
    prefix, tok = train.load(train.STUDENT, r["ad"])
    net = weights.active(prefix, model(tag).resolve()).requires_grad_(False).eval()
    return net, tok


@torch.inference_mode()
def evaluate(tag):
    assert tag in NEW
    net, tok = load(tag)
    prompts = weights.data()
    dest = directory(tag) / "final.jsonl"
    weights.decode(net, tok, prompts, tag, destination=dest)
    assert [r["id"] for r in sw.lines(dest)] == [r["id"] for r in prompts]
    enc, gold = prepare(tok)
    data = teacher_scores(net, tok, enc, gold, 1.0)
    assert len(data) == 288
    digest = weights.sha(model(tag) / sw.ADAPTER)
    compute.save(directory(tag) / "gold.json", {"sha": digest, "gold": data})
    compute.save(
        directory(tag) / "evaluation.json",
        {
            "prefix": frozen.checkpoint_ids()["prefix"],
            "adapter": digest,
            "active": True,
            "generations": {
                "prefix": weights.sha(sw.output(1, "prefix")),
                "final": weights.sha(dest),
            },
            "gold": weights.sha(directory(tag) / "gold.json"),
        },
    )


def run():
    with exclusive(sw.SEED, False) as (check, invoke):
        preflight()
        for tag in NEW:
            check()
            if not (model(tag) / "recipe.json").exists():
                invoke("supervision.lr_sweep", "fit", tag)
            validate(tag)
            if not (directory(tag) / "evaluation.json").exists():
                invoke("supervision.lr_sweep", "evaluate", tag)
            print(
                "Finished training and greedy evaluation", tag, time.time(), flush=True
            )
        compute.save(ROOT / "trained.json", {"new": list(NEW), "reused": BASE})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "run", "fit", "evaluate"))
    parser.add_argument("tag", nargs="?", choices=NEW)
    parser.add_argument("--seed", type=int, choices=[sw.SEED], default=sw.SEED)
    args = parser.parse_args()
    if args.action in ("preflight", "run"):
        {"preflight": preflight, "run": run}[args.action]()
    elif args.tag is None:
        parser.error("missing rate")
    else:
        {"fit": fit, "evaluate": evaluate}[args.action](args.tag)
