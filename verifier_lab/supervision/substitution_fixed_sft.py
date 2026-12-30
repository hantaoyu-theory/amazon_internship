"""One SFT budget across all ProverQA pool sizes, with the same effective batch size."""

import argparse
import itertools
import os
import random
import shutil
import time
from pathlib import Path

from transformers import AutoTokenizer

from . import fixed_sft, flops, train
from . import substitution as ex
from .run_regimes import exclusive

ROOT = Path("runs/substitution_fixed")
VERSION = "fixed-c-r-v1"
C = 3_315_859_551_944_704  # measured two passes through the 512-gold start
R = 36_000_000_000_000_000
SFT_TOLERANCE = 0.001
RL_TOLERANCE = 0.01
LIMIT = 2048
GRID = (256, 512, 1024, LIMIT)
MIDPOINTS = (128, 384, 768, 1536)
PARTS = ("quarter", "half", "three_quarters")
read, save, sha, lines = ex.read, ex.save, ex.sha, ex.lines


def folder(seed, n, label="sft"):
    return ROOT / f"s{seed}" / f"n{n}" / label


def checkpoints_crossed(before, after, target):
    return [
        part for k, part in enumerate(PARTS, 1) if 4 * before < k * target <= 4 * after
    ]


def saved_intervals(seed, before, after, target, *, step=None, steps=None):
    # The original 73/137 processes predate the addition of quarter checkpoints.
    if os.getenv("REPLAY_INTERVALS") == "1" and seed in (73, 137):
        if step is not None:
            return ["half"] if step == round(steps / 2) else []
        return ["half"] if 2 * before < target <= 2 * after else []
    return checkpoints_crossed(before, after, target)


def snapshot(model, cp, step, spent):
    model.save_pretrained(cp)
    save(
        cp / "done.json",
        {"adapter": sha(cp / ex.AD), "step": step, "stage_flops": spent},
    )


def stream(pool, seed):
    order = pool.copy()
    for epoch in itertools.count():
        random.Random(seed + epoch).shuffle(order)
        yield from order


def schedule(pool, costs, seed):
    # Nearest whole question to C. No restarting the batch counter at dataset boundaries.
    spent, visits = 0, []
    for q in stream(pool, seed):
        cost = costs[q["id"]]
        if spent + cost / 2 > C:
            break
        visits.append(q)
        spent += cost
    assert len(visits) >= len(pool) and abs(spent / C - 1) <= SFT_TOLERANCE
    # Match the 512-gold run's ratio of 86 optimizer steps per 512 visits.
    sizes = fixed_sft.split_batches(len(visits), round(len(visits) * 86 / 512))
    assert min(sizes) >= 5 and max(sizes) <= 6
    return visits, sizes, spent


def preflight(seed):
    spec = ex.design(seed)
    gold = ex.examples(spec, "gold")
    tok = AutoTokenizer.from_pretrained(train.STUDENT)
    costs = {}
    for q in gold:
        p = train.tokens(tok, q)
        y = tok.encode(q["reference"], add_special_tokens=False) + [tok.eos_token_id]
        costs[q["id"]] = flops.STUDENT.train(len(p) + len(y) - 1, len(y))
    plans = {}
    for n in ex.GOLD:
        rows = gold[:n]
        visits, sizes, spent = schedule(rows, costs, seed)
        plans[n] = (
            visits,
            {
                "version": VERSION,
                "mode": "warm",
                "n": n,
                "base": train.STUDENT,
                "ad": "",
                "seed": seed,
                "lr": 1.6e-4,
                "steps": len(sizes),
                "ids": ex.ids(rows),
                "data": ex.digest(rows),
                "design": ex.digest(spec),
                "lr_horizon": 1.5 * len(sizes),
                "batches": sizes,
                "visits": len(visits),
                "epochs": len(visits) / n,
                "target_flops": C,
                "planned_flops": spent,
                "stream": ex.digest(ex.ids(visits)),
            },
        )
        print("SFT plan", seed, n, len(visits), len(sizes), spent, flush=True)
    path = ROOT / f"s{seed}" / "design.json"
    design = {
        "version": VERSION,
        "seed": seed,
        "C": C,
        "R": R,
        "flops": flops.VERSION,
        "gold": spec["gold"],
        "verdict": spec["verdict"][:LIMIT],
        "spec": ex.digest(spec),
        "dev": spec["dev"],
        "grid": list(GRID),
        "costs": costs,
        "sft": {str(n): r for n, (_, r) in plans.items()},
    }
    if path.exists():
        assert read(path) == design
    else:
        save(path, design)
    return plans


def verify(path, visits, recipe):
    done = read(path / "done.json")
    assert read(path / "recipe.json") == recipe
    assert done["adapter"] == sha(path / ex.AD) and done["train"] == sha(
        path / "train.jsonl"
    )
    log = lines(path / "train.jsonl")
    assert [row["ids"] for row in log] and [len(row["ids"]) for row in log] == recipe[
        "batches"
    ]
    assert [uid for r in log for uid in r["ids"]] == ex.ids(visits)
    spent = 0
    for i, r in enumerate(log):
        assert r["step"] == i + 1 and r["lr"] == recipe["lr"] * (
            1 - 0.8 * i / recipe["lr_horizon"]
        )
        cost = flops.estimate("warm", r)
        assert cost == r["flops"] and r["updates"] == 1
        spent += sum(cost.values())
        assert spent == r["cumulative_stage_flops"]
    assert (
        spent == recipe["planned_flops"] == done["stage_flops"]
        and abs(spent / C - 1) <= SFT_TOLERANCE
    )


def import_anchor(path, visits, recipe):
    src = ex.folder(73, 512)
    old = read(src / "recipe.json")
    assert all(old[k] == v for k, v in recipe.items() if k in old and k != "batches")
    assert old["batches"] * 2 == recipe["batches"]
    # Copy immutable outputs. The new study can never overwrite the pilot.
    for f in (
        ex.AD,
        "adapter_config.json",
        "train.jsonl",
        "dev.jsonl",
        "evaluation.json",
        "done.json",
    ):
        shutil.copyfile(src / f, path / f)
    cp = path / "half"
    cp.mkdir(exist_ok=True)
    for f in (ex.AD, "adapter_config.json"):
        shutil.copyfile(src / "epoch1" / f, cp / f)
    save(
        cp / "done.json",
        {
            "adapter": sha(cp / ex.AD),
            "step": 86,
            "stage_flops": lines(path / "train.jsonl")[85]["cumulative_stage_flops"],
        },
    )
    verify(path, visits, recipe)
    print("Reused verified 512-gold pilot SFT", path, flush=True)


def fit(visits, recipe, check):
    seed, n = recipe["seed"], recipe["n"]
    path = folder(seed, n)
    if (path / "done.json").exists():
        return verify(path, visits, recipe)
    save(path / "recipe.json", recipe)
    if (seed, n) == (73, 512) and (ex.folder(73, 512) / ex.AD).is_file():
        return import_anchor(path, visits, recipe)
    check()
    print(time.ctime(), "SFT", path, flush=True)
    model, tok, opt = ex.init_sft(seed, recipe["lr"])
    tic = time.monotonic()
    pos = spent = 0
    with (path / "train.jsonl").open("w") as log:
        for i, size in enumerate(recipe["batches"]):
            check()
            pack = visits[pos : pos + size]
            pos += size
            lr = recipe["lr"] * (1 - 0.8 * i / recipe["lr_horizon"])
            row = train.update(model, tok, None, opt, pack, "warm", lr, None, i)
            cost = flops.estimate("warm", row)
            spent += sum(cost.values())
            train.write(
                log,
                dict(
                    row,
                    step=i + 1,
                    lr=lr,
                    ids=ex.ids(pack),
                    flops=cost,
                    cumulative_stage_flops=spent,
                    seconds=time.monotonic() - tic,
                ),
            )
            for part in saved_intervals(
                seed,
                spent - sum(cost.values()),
                spent,
                recipe["planned_flops"],
                step=i + 1,
                steps=recipe["steps"],
            ):
                snapshot(model, path / part, i + 1, spent)
            if (i + 1) % 25 == 0 or pos == len(visits):
                print(
                    time.ctime(),
                    path,
                    i + 1,
                    pos,
                    round(spent / C, 4),
                    row["loss"],
                    flush=True,
                )
    assert spent == recipe["planned_flops"] and pos == len(visits)
    model.save_pretrained(path)
    save(
        path / "done.json",
        {
            "adapter": sha(path / ex.AD),
            "train": sha(path / "train.jsonl"),
            "stage_flops": spent,
        },
    )
    verify(path, visits, recipe)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=ex.SEEDS, default=73)
    p.add_argument("--preflight", action="store_true")
    args = p.parse_args()
    plans = preflight(args.seed)
    sizes = ex.GOLD if args.seed == 73 else ex.GOLD[:-1]
    if args.preflight:
        return
    with exclusive(args.seed, False) as (check, _):
        for n in sizes:
            check()
            fit(*plans[n], check)


if __name__ == "__main__":
    main()
