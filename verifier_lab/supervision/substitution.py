"""Nested FOL/verdict budgets using the reviewed ProverQA release."""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model

from . import fixed_sft, flops, train
from . import verdict_curve as pilot
from .run_regimes import exclusive

ROOT = Path("runs/substitution")
BANK = Path("data/proverqa_release_v1/train")
GOLD = (32, 64, 128, 256, 512)
SEEDS = (73, 137, 293)
read, save, sha, ids, digest = (
    pilot.read,
    pilot.save,
    pilot.sha,
    pilot.ids,
    pilot.digest,
)
AD = pilot.ADAPTER


def folder(seed, n, label="sft"):
    return ROOT / f"s{seed}" / f"n{n}" / label


def lines(p):
    return [json.loads(l) for l in p.read_text().splitlines()]


def design(seed):
    path = ROOT / f"s{seed}" / "design.json"
    prompts = lines(BANK / "prompts.jsonl")
    dev = pilot.dev()
    for key in ("id", "world", "context"):
        assert len({p[key] for p in prompts}) == len(prompts) == 4325
        assert {p[key] for p in prompts}.isdisjoint(p[key] for p in dev)
    assert set(ids(prompts)).isdisjoint(read(Path("supervision/test_ids.json")))
    by_level = []
    for level in ("easy", "medium", "hard"):
        group = [p["id"] for p in prompts if p["id"].startswith(f"proverqa:{level}:")]
        random.Random(f"substitution-v1:{seed}:{level}").shuffle(group)
        by_level.append(group)
    gold = [uid for triple in zip(*by_level) for uid in triple][:512]
    held = set(gold)
    pool = [uid for uid in ids(prompts) if uid not in held]
    random.Random(f"substitution-v1:{seed}:verdict").shuffle(pool)
    assert len(pool) == 3813 and len(held) == 512
    spec = {
        "seed": seed,
        "gold": gold,
        "verdict": pool[:3584],
        "reserve": pool[3584:],
        "dev": digest(dev),
        "files": {
            f: sha(BANK / f) for f in ("prompts.jsonl", "fol.jsonl", "verdicts.jsonl")
        },
    }
    if path.exists():
        assert read(path) == spec
    else:
        save(path, spec)
    return spec


def examples(spec, kind):
    labels = {
        r["id"]: r
        for r in lines(BANK / ("fol.jsonl" if kind == "gold" else "verdicts.jsonl"))
    }
    prompts = {p["id"]: p for p in lines(BANK / "prompts.jsonl")}
    result = []
    for uid in spec[kind]:
        r, l = prompts[uid], labels[uid]
        r.update(dataset="proverqa", layout="schema")
        if kind == "gold":
            r.update(reference="\n".join(l["premises"] + ["⊢ " + l["conclusion"]]))
        else:
            assert kind == "verdict" and l["verdict"] in ("True", "False", "Unknown")
            r.update(y=l["verdict"])
            assert set(r) == {
                "id",
                "world",
                "context",
                "statement",
                "dataset",
                "layout",
                "y",
            }
        result.append(r)
    return result


def init_sft(seed, lr):
    torch.manual_seed(seed)
    base, t = train.load(train.STUDENT, None)
    torch.manual_seed(seed)
    m = get_peft_model(
        base,
        LoraConfig(
            r=flops.RANK,
            lora_alpha=32,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        ),
    )
    flops.validate_model(m, flops.STUDENT)
    opt = torch.optim.AdamW(
        [p for p in m.parameters() if p.requires_grad], lr=lr, fused=True
    )
    return m, t, opt


def fit(seed, n, spec):
    path = folder(seed, n)
    rows = examples(spec, "gold")[:n]
    epochs = max(2, 256 // n)
    sizes = fixed_sft.split_batches(n, max(22, math.ceil(n / 6)))
    steps = len(sizes) * epochs
    recipe = {
        "mode": "warm",
        "n": n,
        "base": train.STUDENT,
        "ad": "",
        "seed": seed,
        "lr": 1.6e-4,
        "epochs": epochs,
        "steps": steps,
        "ids": ids(rows),
        "data": digest(rows),
        "design": digest(spec),
        "lr_horizon": 1.5 * steps,
        "batches": sizes,
    }
    if (path / "done.json").exists():
        done = read(path / "done.json")
        assert (
            read(path / "recipe.json") == recipe
            and sha(path / AD) == done["adapter"]
            and sha(path / "train.jsonl") == done["train"]
        )
        return
    print(time.ctime(), "SFT", seed, n, steps, epochs, flush=True)
    m, t, opt = init_sft(seed, recipe["lr"])
    save(path / "recipe.json", recipe)
    i = spent = 0
    start = time.monotonic()
    with (path / "train.jsonl").open("w") as log:
        for epoch in range(epochs):
            random.Random(seed + epoch).shuffle(rows)
            off = 0
            for size in sizes:
                pack = rows[off : off + size]
                off += size
                lr = recipe["lr"] * (1 - 0.8 * i / recipe["lr_horizon"])
                report = train.update(m, t, None, opt, pack, "warm", lr, None, i)
                cost = flops.estimate("warm", report)
                spent += sum(cost.values())
                i += 1
                train.write(
                    log,
                    dict(
                        report,
                        step=i,
                        lr=lr,
                        epoch=epoch + 1,
                        ids=ids(pack),
                        flops=cost,
                        cumulative_stage_flops=spent,
                        seconds=time.monotonic() - start,
                    ),
                )
            assert off == n
            m.save_pretrained(
                path if epoch + 1 == epochs else path / f"epoch{epoch + 1}"
            )
            print(
                time.ctime(),
                seed,
                n,
                "epoch",
                epoch + 1,
                "step",
                i,
                "loss",
                report["loss"],
                flush=True,
            )
    assert i == steps
    save(
        path / "done.json",
        {
            "adapter": sha(path / AD),
            "train": sha(path / "train.jsonl"),
            "stage_flops": spent,
        },
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--seed", type=int, default=73, choices=SEEDS)
    arg.add_argument("--sizes", type=int, nargs="+", default=GOLD, choices=GOLD)
    args = arg.parse_args()
    with exclusive(args.seed, False) as (check, _):
        spec = design(args.seed)
        for n in args.sizes:
            check()
            fit(args.seed, n, spec)
