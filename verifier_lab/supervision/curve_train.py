"""Replay seed 73 with per-example losses and immutable development checkpoints."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from . import flops, regimes, train

ROOT = Path("runs/curves/s73")
SEED = 73
ARMS = ("warm", "sft", "sft_grpo", "sft_opd")


def original(n, arm):
    if arm == "warm":
        return regimes.path(SEED, n, "sft")
    return Path(f"runs/flops/s73/n{n}/{arm}")


def folder(n, arm):
    return ROOT / f"n{n}" / arm


def read(path):
    return [json.loads(l) for l in path.read_text().splitlines()]


def costs(row, arm):
    return sum(
        (flops.estimate("warm", row) if arm == "warm" else row["flops"]).values()
    )


def milestones(log, arm):
    """Nearest completed minibatch to each target stage FLOP fraction."""
    from itertools import accumulate

    cumulative = list(accumulate(costs(r, arm) for r in log))
    targets = 6 if arm == "warm" else 10
    return {
        min(
            range(1, len(log) + 1),
            key=lambda i: abs(cumulative[i - 1] - cumulative[-1] * j / targets),
        )
        for j in range(1, targets + 1)
    }


class Observer:
    def __init__(self, n, arm):
        self.root = folder(n, arm)
        self.arm = arm
        self.ref = original(n, arm)
        self.log = read(self.ref / "train.jsonl")
        self.points = milestones(self.log, arm)
        if n == 256:
            # Future passes can vary by several steps with online samples.
            # Keep all RL and OPD checkpoints for explicit step-based alignment.
            if arm == "sft":
                self.points.update(round(j * len(self.log) / 10) for j in range(1, 11))
            elif arm == "warm":
                self.points.update(range(64, 385, 64))
        self.fast = n == 256 and arm in ("sft_grpo", "sft_opd")
        self.decoder = None
        self.samples = []
        self.spent = self.updates = 0
        self.history = []

    def rollout(self, net, t, prompts):
        if not self.fast:
            return train.generate(net, t, prompts)
        if self.decoder is None:
            from .curve_decode import Decoder

            self.decoder = Decoder(net)
        return self.decoder.generate(t, prompts, greedy=False)

    def example(self, r, inner, value, tokens):
        self.samples.append((r["id"], inner, value, tokens))

    def batch(self, net, opt, pack, report, recipe):
        step = report["step"]
        self.spent += costs(report, self.arm)
        self.updates += report["updates"]
        entry = {
            "step": step,
            "stage_flops": self.spent,
            "updates": self.updates,
            "ids": [r["id"] for r in pack],
            "samples": self.samples,
        }
        truth = self.log[step - 1] if step <= len(self.log) else {}
        entry["identical_stats"] = all(
            report.get(k) == v
            for k, v in truth.items()
            if k not in ("seconds", "peak_GB")
        ) and bool(truth)
        self.history.append(entry["identical_stats"])
        with (self.root / "observations.jsonl").open("a") as f:
            train.write(f, entry)
        self.samples = []
        # For rollout methods the budget can end one or more minibatches
        # earlier or later as reward variation changes. Always keep the final adapter.
        if (
            step in self.points
            or self.fast
            or (self.arm in {"sft_grpo", "sft_opd"} and step > len(self.log))
        ):
            path = self.root / f"step{step:04d}"
            # Saving must never advance the training random stream.
            with torch.random.fork_rng(devices=[0]):
                net.save_pretrained(path)
            (path / "recipe.json").write_text(
                json.dumps(
                    {
                        "ad": recipe["ad"],
                        "step": step,
                        "stage_flops": self.spent,
                        "updates": self.updates,
                    }
                )
            )

    def finish(self):
        a, b = (
            load_file(p / "adapter_model.safetensors") for p in [self.ref, self.root]
        )
        summary = {
            "decoder": "curve_flash" if self.fast else "sdpa",
            "steps": len(self.history),
            "same_rows": sum(self.history),
            "same_adapter": a.keys() == b.keys()
            and all(torch.equal(a[k], b[k]) for k in a),
            "same_samples": (self.root / "samples.jsonl").read_bytes()
            == (self.ref / "samples.jsonl").read_bytes(),
        }
        print("Verified", self.root, summary)
        (self.root / "complete.json").write_text(json.dumps(summary))


def run(n, arm):
    out = folder(n, arm)
    if (out / "complete.json").exists():
        return
    if (out / "observations.jsonl").exists():
        raise FileExistsError(f"Partial run at {out}")
    recipe = json.loads((original(n, arm) / "recipe.json").read_text())
    _, _, data, _ = regimes.prepare("sft" if arm == "warm" else arm, n, SEED)
    assert recipe["ids"] == [e["id"] for e in data]
    hook = Observer(n, arm)
    train.fit(
        recipe["mode"],
        n,
        SEED,
        out,
        recipe["ad"],
        recipe["lr"],
        data=data,
        batch_size=recipe["batch"],
        flop_budget=recipe.get("stage_target_flops"),
        observer=hook,
    )
    hook.finish()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("size", type=int, choices=[192, 768])
    p.add_argument("arm", choices=ARMS)
    args = p.parse_args()
    run(args.size // 3, args.arm)
