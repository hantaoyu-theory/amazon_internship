"""Separate, nested continued-SFT runs for each cleaned autoformalization dataset."""

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import torch
from transformers import AutoTokenizer

from . import benchmark as bench
from . import clean_names, clean_run, compute, flops, naming, train
from . import verify_clean_models as weights
from .run_regimes import exclusive

ROOT = Path("runs/solo_sft/s73")
SEED, DEV = 73, 150
SIZES = (32, 64, 128)
JOBS = [(ds, n) for n in SIZES for ds in bench.SETS]
BASE_LR = 1.6e-4
FILE = "adapter_model.safetensors"
save = compute.save
sha = clean_names.digest
read = clean_names.read


def path(ds, n, *, root=ROOT):
    assert (ds, n) in JOBS
    return root / ds / f"n{n}"


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def source(ds, n, split):
    with clean_run.cleaned():
        rows = bench.dataset(
            ds, split, n, "sft" if split == "train" else "prompt", SEED
        )
    for r in rows:
        r["layout"] = "schema"
        assert set(r) == {
            "id",
            "dataset",
            "world",
            "layout",
            "context",
            "statement",
        } | ({"reference"} if split == "train" else set())
        if split == "train":
            assert r["reference"] == naming.clean_text(ds, r["reference"])
    for key in ["world", "id", "context"]:
        assert len({x[key] for x in rows}) == n
    return rows


def ids(rows):
    return [x["id"] for x in rows]


def estimate(tok, row):
    p = len(train.tokens(tok, row))
    r = len(tok.encode(row["reference"], add_special_tokens=False)) + 1
    return flops.STUDENT.train(p + r - 1, r)


def preflight():
    bank = clean_names.verify()
    old = read(clean_run.ROOT / "design.json")
    test = set(read(Path("supervision/test_ids.json")))
    tok = AutoTokenizer.from_pretrained(train.STUDENT, padding_side="left")
    design = {
        "seed": SEED,
        "base": train.STUDENT,
        "per_question": flops.TARGET_PER_PROBLEM,
        "version": bank["version"],
        "rules": bank["rules"],
        "estimator": flops.VERSION,
        "training": {},
        "dev": {},
        "dev_n": DEV,
        "lr": [BASE_LR, compute.LRS["sft"]],
        "batch": [train.BATCH, compute.BATCH_SIZE],
    }
    for ds in bench.SETS:
        t = source(ds, max(SIZES), "train")
        d = source(ds, DEV, "dev")
        for k in ("world", "id", "context"):
            assert {x[k] for x in t}.isdisjoint(x[k] for x in d)
        assert test.isdisjoint(ids(t) + ids(d))
        assert ids(t[:64]) == [
            k for k in old["training"]["ids"] if k.startswith(ds + ":")
        ]
        assert ids(d[:32]) == [k for k in old["dev_ids"] if k.startswith(ds + ":")]
        design["dev"][ds] = {"ids": ids(d), "sha256": digest(d)}
        costs = {x["id"]: estimate(tok, x) for x in t}
        design["training"][ds] = {}
        for n in SIZES:
            sub = t[:n]
            subcosts = {k: costs[k] for k in ids(sub)}
            target = n * flops.TARGET_PER_PROBLEM
            assert 4 * sum(subcosts.values()) <= target
            design["training"][ds][str(n)] = {
                "dataset": ds,
                "ids": ids(sub),
                "sha256": digest(sub),
                "target_flops": target,
                "bank": bank["version"],
                "costs": subcosts,
                "fol_used": n,
                "verdicts_used": 0,
            }
            print(
                ds, n, "prefix fraction", round(3 * sum(subcosts.values()) / target, 4)
            )
    file = ROOT / "design.json"
    if file.exists():
        assert read(file) == design
    else:
        save(file, design)


class Checkpoints:
    """Save adapters at every complete epoch, plus per-step IDs and realized cost."""

    def __init__(self, root):
        self.root = root
        self.visits = 0
        self.log = []

    def example(self, *args):
        pass

    def batch(self, net, opt, pack, report, recipe):
        self.visits += len(pack)
        e, extra = divmod(self.visits, len(recipe["ids"]))
        self.log.append(
            {
                "ids": ids(pack),
                "step": report["step"],
                "flops": sum(flops.estimate(recipe["mode"], report).values()),
            }
        )
        save(self.root / "visits.json", self.log)
        if not extra and e != recipe["epochs"]:
            p = self.root / f"epoch{e}"
            with torch.random.fork_rng(devices=[0]):
                net.save_pretrained(p)
            save(
                p / "recipe.json",
                dict(
                    recipe,
                    steps=report["step"],
                    epochs=e,
                    intermediate=True,
                    stage_flops=sum(x["flops"] for x in self.log),
                ),
            )


def audit(ds, n, *, root=ROOT):
    spec = read(root / "design.json")["training"][ds][str(n)]
    schedule = spec.get("schedule")
    d = path(ds, n, root=root)
    total = 0
    out = {}
    for stage in ("initial", "continued_sft"):
        first = stage == "initial"
        sub = d / stage
        r = read(sub / "recipe.json")
        assert r["mode"] == ("warm" if first else "sft")
        assert r["base"] == train.STUDENT and r["seed"] == SEED
        assert r["ad"] == ("" if first else str(d / "initial"))
        assert r["lr"] == (BASE_LR if first else compute.LRS["sft"])
        if schedule:
            assert r["batch"] == max(schedule[stage])
        else:
            assert r["batch"] == (train.BATCH if first else compute.BATCH_SIZE)
        assert r["ids"] == spec["ids"] and not r["teacher"]
        assert all(r["experiment"][k] == v for k, v in spec.items())
        visits = read(sub / "visits.json")
        log = list(map(json.loads, (sub / "train.jsonl").read_text().splitlines()))
        assert len(log) == r["steps"] == len(visits)
        if schedule:
            assert [b["prompts"] for b in log] == schedule[stage]
        order = spec["ids"].copy()
        seen = cost = 0
        for i, (b, v) in enumerate(zip(log, visits, strict=True)):
            epoch, off = divmod(seen, n)
            if off == 0:
                if first:
                    random.Random(SEED + epoch).shuffle(order)
                else:
                    order = spec["ids"].copy()
                    random.Random(f"timed:{SEED}:{epoch}").shuffle(order)
            count = b["prompts"]
            assert v["step"] == b["step"] == i + 1
            assert 0 < count <= r["batch"] and order[off : off + count] == v["ids"]
            assert (
                b["updates"] == 1
                and math.isfinite(b["loss"])
                and b["grad"] > 0
                and math.isfinite(b["grad"])
            )
            assert b["teacher_tokens"] == b["rollout_tokens"] == 0
            assert (
                v["flops"]
                == sum(spec["costs"][k] for k in v["ids"])
                == sum(flops.estimate(r["mode"], b).values())
            )
            if first and schedule:
                assert b["ids"] == v["ids"]
                assert math.isclose(b["lr"], r["lr"] * (1 - 0.8 * i / len(log)))
            if not first:
                assert (
                    b["ids"] == v["ids"]
                    and b["cumulative_stage_flops"] == cost + v["flops"]
                )
                assert r["experiment"]["prefix_sha256"] == out["initial"]["adapter"]
                assert math.isclose(
                    b["lr"], r["lr"] * (1 - 0.8 * cost / r["stage_target_flops"])
                )
            cost += v["flops"]
            seen += count
        assert r["epochs"] == seen / n
        if first:
            if schedule:
                assert seen == 3 * max(SIZES)
            else:
                assert seen == 3 * n and len(log) == 3 * math.ceil(n / train.BATCH)
        else:
            assert (
                r["stage_flops"] == cost
                and r["stage_target_flops"] == spec["target_flops"] - total
                and seen >= n
            )
        total += cost
        out[stage] = {
            "adapter": sha(sub / FILE),
            "flops": cost,
            "visits": seen,
            "steps": len(log),
            "epochs": seen / n,
        }
    gap = total - spec["target_flops"]
    assert (
        abs(gap) <= max(spec["costs"].values()) / 2
        and abs(gap) < 0.01 * spec["target_flops"]
    )
    out.update(
        total_flops=total,
        target_flops=spec["target_flops"],
        deviation=gap / spec["target_flops"],
    )
    if (d / "audit.json").is_file():
        assert read(d / "audit.json") == out
    else:
        save(d / "audit.json", out)
    return out


def fit(ds, n, *, root=ROOT):
    d = path(ds, n, root=root)
    spec = read(root / "design.json")["training"][ds][str(n)]
    schedule = spec.get("schedule")
    warm_epochs = 3 * max(SIZES) // n if schedule else 3
    initial = d / "initial"
    for first in (True, False):
        dest = initial if first else d / "continued_sft"
        if (dest / "recipe.json").exists():
            continue
        if dest.exists():
            raise FileExistsError(dest)
        data = source(ds, n, "train")
        assert digest(data) == spec["sha256"] and ids(data) == spec["ids"]
        opts = {}
        meta = spec.copy()
        if not first:
            spent = compute.prefix_flops(initial)
            assert spent == warm_epochs * sum(spec["costs"].values())
            assert read(initial / "recipe.json")["ids"] == spec["ids"]
            meta.update(prefix_sha256=sha(initial / FILE), prefix_flops=spent)
            opts = {
                "batch_size": compute.BATCH_SIZE,
                "flop_budget": spec["target_flops"] - spent,
                "solo_costs": spec["costs"],
            }
        if schedule:
            plan = schedule[dest.name]
            opts.update(solo_batches=plan, batch_size=max(plan))
            if first:
                opts["passes"] = warm_epochs
        train.fit(
            "warm" if first else "sft",
            n,
            SEED,
            dest,
            "" if first else str(initial),
            BASE_LR if first else compute.LRS["sft"],
            data=data,
            metadata=meta,
            observer=Checkpoints(dest),
            **opts,
        )
    print("Training verified", ds, n, audit(ds, n, root=root), flush=True)


@torch.inference_mode()
def evaluate(ds, n, *, root=ROOT):
    d = path(ds, n, root=root)
    spec = read(root / "design.json")["dev"][ds]
    prompts = source(ds, DEV, "dev")
    assert digest(prompts) == spec["sha256"] and ids(prompts) == spec["ids"]
    report = audit(ds, n, root=root)
    prefix, tok = train.load(train.STUDENT, str(d / "initial"))
    net = (
        weights.active(prefix, (d / "continued_sft").resolve())
        .requires_grad_(False)
        .eval()
    )
    dest = d / "final.jsonl"
    rows = weights.decode(net, tok, prompts, f"{ds} n={n}", destination=dest)
    assert ids(rows) == spec["ids"]
    save(
        d / "evaluation.json",
        {
            "active": True,
            "adapter": report["continued_sft"]["adapter"],
            "initial": report["initial"]["adapter"],
            "outputs_sha256": sha(dest),
            "dev_sha256": digest(prompts),
        },
    )


def run():
    with exclusive(SEED, False) as (check, invoke):
        preflight()
        for ds, n in JOBS:
            check()
            d = path(ds, n)
            if not (d / "audit.json").exists():
                invoke("supervision.solo_sft", "fit", ds, n)
            a = audit(ds, n)
            if not (d / "evaluation.json").exists():
                invoke("supervision.solo_sft", "evaluate", ds, n)
            m = read(d / "evaluation.json")
            assert m["outputs_sha256"] == sha(d / "final.jsonl")
            assert m["adapter"] == a["continued_sft"]["adapter"] and m["active"]
            print("Finished", ds, n, flush=True)
        save(ROOT / "finished.json", {"jobs": JOBS, "split": "dev"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["preflight", "fit", "audit", "evaluate", "run"]
    )
    parser.add_argument("dataset", choices=bench.SETS, nargs="?")
    parser.add_argument("size", type=int, choices=SIZES, nargs="?")
    parser.add_argument("--seed", type=int, choices=[SEED], default=SEED)
    args = parser.parse_args()
    if args.action in ("run", "preflight"):
        {"run": run, "preflight": preflight}[args.action]()
    else:
        {"fit": fit, "evaluate": evaluate, "audit": audit}[args.action](
            args.dataset, args.size
        )
