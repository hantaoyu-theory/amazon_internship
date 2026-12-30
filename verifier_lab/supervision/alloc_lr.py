"""Complete the 1e-4 allocation comparison from the archived SFT checkpoints."""

import argparse

import torch

from . import clean_run, compute, lr_sweep, train
from . import clean_sweep as sw
from . import verify_clean_models as weights
from .run_regimes import exclusive

RATE = "1e-4"
ROOT = sw.ROOT / ("lr_" + RATE)
NEW = tuple(e for e in sw.EPOCHS if e != 1)


def directory(epoch):
    if epoch not in sw.EPOCHS:
        raise ValueError(epoch)
    if epoch == 1:
        return lr_sweep.directory(RATE)
    return ROOT / f"e{epoch}"


def model(epoch):
    return directory(epoch) / "grpo"


def config(epoch):
    # The three-epoch reference was the original clean run, prior to the switch study.
    data, meta, old = clean_run.job("grpo") if epoch == 3 else sw.job(epoch)
    prior = sw.read(sw.end(epoch) / "recipe.json")
    assert meta == prior["experiment"] and meta["verdicts_used"] == 0
    assert [r["id"] for r in data] == prior["ids"] == list(old.refs)
    assert not any(set(r) & {"reference", "y", "verdict"} for r in data)
    assert prior["lr"] == float(lr_sweep.BASE)
    assert prior["ad"] == str(sw.start(epoch))
    assert prior["stage_target_flops"] == sw.BUDGET - sw.cost(epoch)
    assert meta["prefix_sha256"] == weights.sha(sw.start(epoch) / sw.ADAPTER)
    return data, meta, clean_run.CleanRecorder(old.refs, model(epoch))


def validate(epoch):
    old = sw.read(sw.end(epoch) / "recipe.json")
    new = sw.read(model(epoch) / "recipe.json")
    assert new["lr"] == float(RATE)
    assert old["lr"] == float(lr_sweep.BASE)
    varying = {"lr", "steps", "epochs", "stage_flops"}
    for key in (old.keys() | new.keys()) - varying:
        assert old[key] == new[key], (epoch, key)
    assert new["experiment"]["prefix_sha256"] == weights.sha(
        sw.start(epoch) / sw.ADAPTER
    )
    return new


def preflight():
    sw.preflight()
    assert sw.read(lr_sweep.ROOT / "audit_1e-4.json")["matched"]
    validate(1)
    rows = {}
    for e in sw.EPOCHS:
        _, meta, _ = config(e)
        rows[str(e)] = {
            "sft": str(sw.start(e)),
            "sft_sha256": meta["prefix_sha256"],
            "sft_flops": sw.cost(e),
            "grpo_flops_target": sw.BUDGET - sw.cost(e),
            "sft_dev_sha256": weights.sha(sw.output(e, "prefix")),
            "grpo": str(model(e)),
        }
    spec = {
        "rate": float(RATE),
        "target": sw.BUDGET,
        "epochs": rows,
        "new": list(NEW),
        "seed": sw.SEED,
        "dev": [r["id"] for r in weights.data()],
        "sft_control": weights.sha(clean_run.SFT / sw.ADAPTER),
    }
    dest = ROOT / "design.json"
    if dest.exists():
        assert sw.read(dest) == spec
    else:
        compute.save(dest, spec)
    print("Verified unchanged SFT inputs, budgets and evaluation prompts", flush=True)


def fit(epoch):
    assert epoch in NEW
    if model(epoch).exists():
        raise FileExistsError(model(epoch))
    data, meta, observer = config(epoch)
    train.fit(
        "grpo",
        sw.N,
        sw.SEED,
        model(epoch),
        str(sw.start(epoch)),
        float(RATE),
        data=data,
        metadata=meta,
        observer=observer,
        batch_size=compute.BATCH_SIZE,
        flop_budget=sw.BUDGET - sw.cost(epoch),
        already_covered=epoch != 3,
    )
    validate(epoch)


@torch.inference_mode()
def evaluate(epoch):
    assert epoch in NEW
    recipe = validate(epoch)
    prefix, tok = train.load(train.STUDENT, recipe["ad"])
    net = weights.active(prefix, model(epoch).resolve()).requires_grad_(False).eval()
    prompts = weights.data()
    plan = sw.read(ROOT / "design.json")
    assert [r["id"] for r in prompts] == plan["dev"]
    dest = directory(epoch) / "final.jsonl"
    weights.decode(net, tok, prompts, f"e{epoch}", destination=dest)
    assert [r["id"] for r in sw.lines(dest)] == plan["dev"]
    sha = weights.sha(sw.output(epoch, "prefix"))
    assert sha == plan["epochs"][str(epoch)]["sft_dev_sha256"]
    compute.save(
        directory(epoch) / "evaluation.json",
        {
            "prefix": recipe["experiment"]["prefix_sha256"],
            "adapter": weights.sha(model(epoch) / sw.ADAPTER),
            "active": True,
            "generations": {"prefix": sha, "final": weights.sha(dest)},
        },
    )


def run():
    with exclusive(sw.SEED, False) as (check, invoke):
        preflight()
        for e in NEW:
            check()
            if not (model(e) / "recipe.json").exists():
                invoke("supervision.alloc_lr", "fit", e)
            validate(e)
            if not (directory(e) / "evaluation.json").exists():
                invoke("supervision.alloc_lr", "evaluate", e)
            print("Finished", e, "SFT epochs + GRPO", RATE, flush=True)
        compute.save(
            ROOT / "finished.json",
            {"trained": list(NEW), "reused": [1, "continued_sft"], "split": "dev"},
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["run", "preflight", "fit", "evaluate"])
    p.add_argument("epoch", type=int, choices=NEW, nargs="?")
    p.add_argument("--seed", type=int, choices=[sw.SEED], default=sw.SEED)
    args = p.parse_args()
    if args.action in ("run", "preflight"):
        {"run": run, "preflight": preflight}[args.action]()
    elif args.epoch is None:
        p.error("missing epoch")
    else:
        {"fit": fit, "evaluate": evaluate}[args.action](args.epoch)
