"""Score saved intermediate adapters on the same ProverQA development prompts as the endpoints."""

import argparse
import os
import tempfile
from pathlib import Path

import torch

from . import substitution as ex
from . import substitution_rl as rl
from .substitution_fixed_sft import PARTS, ROOT, folder


def validate_checkpoint(p):
    parent = p.parent
    cp = ex.read(p / "done.json")
    done = ex.read(parent / "done.json")
    assert done["train"] == ex.sha(parent / "train.jsonl")
    rows = ex.lines(parent / "train.jsonl")
    assert 0 < cp["step"] < len(rows)
    assert rows[cp["step"] - 1]["cumulative_stage_flops"] == cp["stage_flops"]
    assert 0 < cp["stage_flops"] < done["stage_flops"]
    assert cp["adapter"] == ex.sha(p / ex.AD)
    return cp


def replay(d, dev):
    """Check byte-for-byte agreement with a previously decoded midpoint."""
    ref = folder(73, 64, "v2048") / "half"
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        for name in ("done.json", "adapter_config.json", ex.AD):
            os.symlink((ref / name).resolve(), out / name)
        rl.evaluate(d, out, dev)
        assert ex.read(out / "evaluation.json") == ex.read(ref / "evaluation.json")
    print("Exact dev output replay", ref, flush=True)


@torch.no_grad()
def base(d, dev):
    # Zero LoRA output matrices leave the frozen backbone unchanged and let us
    # use the very same unmerged inference graph at 0% of the SFT budget.
    p = ROOT / "base"
    if not (p / "done.json").exists():
        names = [w for k, w in d.net.named_parameters() if ".lora_B." in k]
        assert len(names) == 196 and all(w.requires_grad for w in names)
        for w in names:
            w.zero_()
        d.net.save_pretrained(p)
        ex.save(
            p / "done.json", {"adapter": ex.sha(p / ex.AD), "step": 0, "stage_flops": 0}
        )
    rl.restore(d, p)
    assert (
        not torch.stack(
            [w.count_nonzero() for k, w in d.net.named_parameters() if ".lora_B." in k]
        )
        .any()
        .item()
    )
    rl.evaluate(d, p, dev)


def checkpoints(seeds):
    priority = [(64, "v256"), (128, "v512")]
    for seed in seeds:
        runs = sorted((ROOT / f"s{seed}").glob("n*/*/evaluation.json"))

        def order(ep):
            m, arm = int(ep.parent.parent.name[1:]), ep.parent.name
            return ((m, arm) not in priority, m, 0 if arm == "sft" else int(arm[1:]))

        for ep in sorted(runs, key=order):
            for part in PARTS:
                p = ep.parent / part
                if (p / "done.json").is_file() and not (p / "evaluation.json").exists():
                    validate_checkpoint(p)
                    yield p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds", type=int, nargs="+", choices=ex.SEEDS, default=ex.SEEDS
    )
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--base", action="store_true")
    args = parser.parse_args()
    queue = list(checkpoints(args.seeds))
    print("Pending intermediate evaluations", len(queue), flush=True)
    if not (queue or args.base or args.replay):
        return
    torch.cuda.set_per_process_memory_fraction(0.30)
    free, total = torch.cuda.mem_get_info()
    if free < total * 0.39:
        raise RuntimeError("Insufficient free memory to run alongside training")
    dev = ex.pilot.dev()
    assert len(dev) == 150
    d = rl.Decoder(*ex.pilot.checked_model(folder(73, 32)))
    if args.replay:
        replay(d, dev)
    for p in queue:
        if Path("STOP").exists():
            return
        rl.evaluate(d, p, dev)
        print(
            "Peak GiB", round(torch.cuda.max_memory_reserved() / 2**30, 2), flush=True
        )
    if args.base and not Path("STOP").exists():
        base(d, dev)


if __name__ == "__main__":
    main()
