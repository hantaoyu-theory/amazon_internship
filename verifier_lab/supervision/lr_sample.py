"""Use the frozen diagnostic's exact evaluation draws for each new GRPO policy."""

import argparse
import time
from pathlib import Path

import torch

from . import clean_sweep as sw
from . import compute, train
from . import frozen_grpo as f
from . import lr_sweep as lr
from . import verify_clean_models as weights
from .run_regimes import exclusive


def sample_dir(tag):
    return f.ROOT if tag == lr.BASE else lr.directory(tag)


def schedule(tag):
    plan = sw.read(f.ROOT / "design.json")
    common = sw.read(lr.ROOT / "design.json")
    assert weights.sha(f.ROOT / "design.json") == common["frozen_schedule"]
    assert plan["weights"] == f.checkpoint_ids() == common["weights"]
    ev = sw.read(lr.directory(tag) / "evaluation.json")
    assert ev["prefix"] == plan["weights"]["prefix"] and ev["active"]
    assert ev["adapter"] == weights.sha(lr.model(tag) / sw.ADAPTER)
    assert plan["torch"] == str(torch.__version__)
    return dict(plan, weights={"prefix": ev["prefix"], "adapter": ev["adapter"]})


@torch.inference_mode()
def sample(tag):
    assert tag in lr.NEW
    start = time.monotonic()
    net, tok = lr.load(tag)
    plan = schedule(tag)
    prompts, refs = f.inputs()
    enc = {k: train.tokens(tok, r) for k, r in prompts.items()}
    assert f.batches(prompts, enc) == plan["batches"]
    assert (
        plan["top_p"],
        plan["top_k"],
        plan["n"],
        plan["temperature"],
        plan["limit"],
    ) == (1.0, 0, f.DRAWS, train.TEMP, train.LIMIT)
    directory = sample_dir(tag)
    dest = directory / "sampling_design.json"
    if dest.exists():
        assert sw.read(dest) == plan
    else:
        compute.save(dest, plan)
    archived = sw.read(f.ROOT / "samples.json")
    files = {}
    for j, job in enumerate(plan["batches"]):
        assert not Path("STOP").exists()
        old = f.path(j, "before")
        assert weights.sha(old) == archived[old.name]
        files[old.name] = archived[old.name]
        path = directory / "samples" / f.path(j, "after").name
        records = f.sample_batch(net, tok, enc, refs, job, "after", path)
        files[path.name] = weights.sha(path)
        print(
            tag,
            f"{j + 1}/{len(plan['batches'])}",
            job["split"],
            "passed",
            sum(x["reward"] for x in records),
            "of",
            len(records),
            "sec",
            round(time.monotonic() - start),
            flush=True,
        )
    assert plan == schedule(tag)
    compute.save(directory / "samples.json", files)


def run():
    assert (lr.ROOT / "trained.json").exists()
    with exclusive(sw.SEED, False) as (check, invoke):
        for tag in lr.NEW:
            check()
            if not (sample_dir(tag) / "samples.json").exists():
                invoke("supervision.lr_sample", "sample", tag)
        compute.save(
            lr.ROOT / "sampled.json", {"rates": list(lr.RATES), "draws": f.DRAWS}
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "sample"])
    parser.add_argument("tag", choices=lr.NEW, nargs="?")
    parser.add_argument("--seed", type=int, choices=[sw.SEED], default=sw.SEED)
    args = parser.parse_args()
    if args.action == "run":
        run()
    elif not args.tag:
        parser.error("missing rate")
    else:
        sample(args.tag)
