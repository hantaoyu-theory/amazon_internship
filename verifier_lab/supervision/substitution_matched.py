"""Independent verdict-only continuations at a single FLOP budget across all data sizes."""

import argparse
import itertools
import math
import random
import time

import torch

from . import substitution as ex
from . import substitution_rl as rl
from . import train
from .run_regimes import exclusive
from .substitution_fixed_sft import (
    GRID,
    LIMIT,
    MIDPOINTS,
    PARTS,
    RL_TOLERANCE,
    ROOT,
    SFT_TOLERANCE,
    VERSION,
    C,
    R,
    folder,
    lines,
    read,
    save,
    saved_intervals,
    sha,
    snapshot,
)

BATCH = 24
FINISH = 0.001
CONFIRM = ((32, 512), (32, 1024), (64, 256), (64, 1024), (128, 2048))


def rate_at(spent):
    assert 0 <= spent < R
    return ex.pilot.LR * (1 - 0.8 * spent / R)


def next_batch(spent, count, unique):
    """Fixed question batches until the final few groups. Charge all sampled tokens."""
    assert 0 < unique <= LIMIT and (count > 0) == (spent > 0)
    if spent >= R * (1 - FINISH) and count >= unique:
        return 0
    if spent >= R:
        raise ValueError("GRPO budget exhausted before full label coverage")
    if not count:
        return BATCH
    # Be conservative near the end because mixed groups require two backward passes.
    typical = max(12e12, spent / count)
    return min(BATCH, max(1, math.floor(0.75 * (R - spent) / typical)))


def visits(pool, seed):
    """One shared randomized prefix followed by new shuffles of that prefix alone."""
    yield from pool
    for epoch in itertools.count(1):
        extra = pool.copy()
        random.Random(f"substitution-v1:{seed}:repeat:{epoch}").shuffle(extra)
        yield from extra


def validate_stage(path, plan, pool):
    done = read(path / "done.json")
    recipe = read(path / "recipe.json")
    assert all(recipe[k] == v for k, v in plan.items())
    assert done["adapter"] == sha(path / ex.AD) != plan["start"]
    assert done["train"] == sha(path / "train.jsonl")
    assert done["rollouts"] == sha(path / "rollouts.jsonl")
    assert abs(done["stage_flops"] / R - 1) <= RL_TOLERANCE
    rows = lines(path / "train.jsonl")
    schedule = visits(pool, plan["seed"])
    seen = []
    spent = updates = 0
    for step, row in enumerate(rows):
        assert row["step"] == step and row["lr"] == rate_at(spent)
        n = next_batch(spent, len(seen), len(pool))
        assert n == recipe["batches"][step] and 0 < n <= BATCH
        pack = list(itertools.islice(schedule, n))
        assert row["ids"] == ex.ids(pack)
        seen.extend(pack)
        updates += row["updates"]
        spent += sum(row["flops"].values())
        assert spent == row["cumulative_stage_flops"]
    assert next_batch(spent, len(seen), len(pool)) == 0
    assert len(rows) == recipe["steps"] == len(recipe["batches"])
    assert done["stage_flops"] == spent and updates == done["updates"] > 0
    assert ex.ids(seen) == recipe["ids"] and recipe["data"] == ex.digest(seen)
    assert recipe["visits"] == len(seen) and recipe["epochs"] == len(seen) / len(pool)
    assert set(ex.ids(seen)) == set(ex.ids(pool))


def continuation(d, seed, m, x, spec, verdict, dev, check):
    assert m in ex.GOLD[:-1] and x in (*GRID, *MIDPOINTS)
    path = folder(seed, m, f"v{x}")
    src = folder(seed, m)
    pool = verdict[:x]
    assert len(set(ex.ids(pool))) == x and ex.ids(pool) == spec["verdict"][:x]
    assert set(ex.ids(pool)).isdisjoint(spec["gold"])
    assert all("reference" not in q for q in pool)
    assert (
        train.GROUP == 4
        and train.TEMP == 0.8
        and train.LIMIT == 768
        and ex.pilot.LR == 0.0001
    )
    start = sha(src / ex.AD)
    base = read(src / "done.json")
    assert base["adapter"] == start and abs(base["stage_flops"] / C - 1) < SFT_TOLERANCE
    plan = {
        "version": VERSION,
        "mode": "grpo",
        "reward": "verdict",
        "n": m,
        "seed": seed,
        "start": start,
        "design": ex.digest(spec),
        "unique": x,
        "pool": ex.digest(pool),
        "lr": ex.pilot.LR,
        "group": train.GROUP,
        "temperature": train.TEMP,
        "limit": train.LIMIT,
        "target_flops": R,
        "tolerance": RL_TOLERANCE,
        "batch": BATCH,
        "stop_fraction": 1 - FINISH,
    }
    if (path / "done.json").exists():
        validate_stage(path, plan, pool)
        return rl.evaluate(d, path, dev)
    print(time.ctime(), "Fixed GRPO", path, "target", R, flush=True)
    if (path / "plan.json").exists():
        assert read(path / "plan.json") == plan
    save(path / "plan.json", plan)
    rl.restore(d, src)
    net = d.net
    opt = torch.optim.AdamW(
        [p for p in net.parameters() if p.requires_grad], lr=ex.pilot.LR, fused=True
    )
    torch.manual_seed(seed)
    schedule = visits(pool, seed)
    seen = []
    sizes = []
    spent = updates = 0
    tic = time.monotonic()
    with (
        (path / "train.jsonl").open("w") as log,
        (path / "rollouts.jsonl").open("w") as trace,
    ):
        while size := next_batch(spent, len(seen), x):
            check()
            i = len(sizes)
            pack = list(itertools.islice(schedule, size))
            stats = rl.update(d, opt, pack, rate_at(spent), i, trace)
            seen.extend(pack)
            sizes.append(size)
            updates += stats["updates"]
            last = spent
            spent += sum(stats["flops"].values())
            train.write(
                log,
                dict(
                    stats, cumulative_stage_flops=spent, seconds=time.monotonic() - tic
                ),
            )
            for part in saved_intervals(seed, last, spent, R):
                snapshot(net, path / part, i + 1, spent)
            print(
                time.ctime(),
                path,
                i + 1,
                len(seen),
                stats["variable_groups"],
                updates,
                round(100 * spent / R, 3),
                flush=True,
            )
    assert set(ex.ids(seen)) == set(ex.ids(pool)) and updates
    ratio = spent / R
    save(
        path / "recipe.json",
        dict(
            plan,
            visits=len(seen),
            steps=len(sizes),
            batches=sizes,
            ids=ex.ids(seen),
            data=ex.digest(seen),
            epochs=len(seen) / x,
        ),
    )
    net.save_pretrained(path)
    end = sha(path / ex.AD)
    assert end != start
    if abs(ratio - 1) > RL_TOLERANCE:
        raise ValueError(f"GRPO cost ratio {ratio} outside tolerance for {path}")
    save(
        path / "done.json",
        {
            "adapter": end,
            "train": sha(path / "train.jsonl"),
            "rollouts": sha(path / "rollouts.jsonl"),
            "updates": updates,
            "stage_flops": spent,
            "ratio": ratio,
        },
    )
    validate_stage(path, plan, pool)
    rl.evaluate(d, path, dev)


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--seed", type=int, default=73, choices=ex.SEEDS)
    arg.add_argument("--jobs", nargs="*", help="m.x, e.g. 32.512")
    arg.add_argument("--refine", action="store_true")
    args = arg.parse_args()
    seed = args.seed
    if args.jobs is not None:
        jobs = [tuple(map(int, key.split("."))) for key in args.jobs]
    elif args.refine:
        assert seed == 73
        jobs = [
            tuple(map(int, r["job"].split(".v")))
            for r in read(ROOT / "followup.json")
            if not r["complete"]
        ]
        assert all(x in MIDPOINTS for _, x in jobs)
    elif seed == 73:
        # Test the largest pool first and compare its smallest counterpart next.
        jobs = [(m, x) for m in ex.GOLD[:-1] for x in (LIMIT, 256, 512, 1024)]
        assert set(jobs) == set(itertools.product(ex.GOLD[:-1], GRID))
    else:
        jobs = list(CONFIRM)
    assert all(m in ex.GOLD[:-1] and x in (*GRID, *MIDPOINTS) for m, x in jobs)
    sizes = ex.GOLD if seed == 73 else ex.GOLD[:-1]
    with exclusive(seed, False) as (check, _):
        spec = ex.design(seed)
        design = read(ROOT / f"s{seed}" / "design.json")
        assert (design["C"], design["R"], design["spec"]) == (C, R, ex.digest(spec))
        for m in sizes:
            path = folder(seed, m)
            assert read(path / "recipe.json") == design["sft"][str(m)]
            done = read(path / "done.json")
            assert done["adapter"] == sha(path / ex.AD) and done["train"] == sha(
                path / "train.jsonl"
            )
        net, tok = ex.pilot.checked_model(folder(seed, sizes[0]))
        d = rl.Decoder(net, tok)
        rl.validate(d, spec)
        dev = ex.pilot.dev()
        verdict = ex.examples(spec, "verdict")[:LIMIT]

        def evaluate_saved(path):
            for part in PARTS:
                if (path / part / "done.json").is_file():
                    check()
                    rl.evaluate(d, path / part, dev)

        for m in sizes:
            check()
            rl.evaluate(d, folder(seed, m), dev)
            evaluate_saved(folder(seed, m))
        for m, x in jobs:
            check()
            continuation(d, seed, m, x, spec, verdict, dev, check)
            evaluate_saved(folder(seed, m, f"v{x}"))
    print(time.ctime(), "finished fixed", seed, jobs, flush=True)


if __name__ == "__main__":
    main()
