"""One independent, one-pass GRPO run for each additional ProverQA verdict budget."""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import PeftModel
from safetensors.torch import load_file

from . import flops, provergen, train
from . import prover_curve as curve
from . import proverqa_expanded as bank
from . import verify_clean_models as weights
from .run_regimes import exclusive

ROOT = Path("runs/verdict_curve/s73")
SEED, DS = 73, "proverqa"
GOLD = (32, 64)
SMALL = (16, 64, 256)
MAXIMUM = 1024
BUDGETS = (*SMALL, MAXIMUM)
LR = 1e-4
BATCH = 24
ADAPTER = "adapter_model.safetensors"
read, save, sha = curve.read, curve.save, curve.sha
ids, digest = curve.base.ids, curve.base.digest


def dest(n, k):
    return ROOT / f"n{n}" / f"v{k}"


def start(n):
    j = next(
        x
        for x in read(curve.ROOT / "plan.json")["jobs"]
        if x["n"] == n and x["step"] == curve.STEPS[n][1]
    )
    d = Path(j["path"])
    r = read(d / "recipe.json")
    assert sha(d / ADAPTER) == j["adapter"]
    assert (
        r["steps"] == j["step"]
        and r["ad"] == ""
        and r["mode"] == "warm"
        and r["seed"] == SEED
    )
    assert r["base"] == train.STUDENT and r["n"] == n and r["stage_flops"] == j["flops"]
    assert (
        r["ids"]
        == read(curve.fixed.ROOT / "design.json")["training"][DS][str(n)]["ids"]
    )
    return j


def batches(k):
    # All arms see the exact same first 16. Subsequent batches use the established 24.
    assert k >= 16
    return [16] + [min(BATCH, k - i) for i in range(16, k, BATCH)]


def sft_ids(n):
    return read(curve.fixed.ROOT / "design.json")["training"][DS][str(n)]["ids"]


def pool():
    """Draw only from the released prompt and verdict views. Freeze before use."""
    meta = read(bank.ROOT / "manifest.json")
    assert meta["z3"] and meta["groups"]["train"]["rows"] == 6050
    for file in (
        "eligible_train_ids.json",
        "train/prompts.jsonl",
        "train/verdicts.jsonl",
    ):
        assert sha(bank.ROOT / file) == meta["files"][file]
    eligible = set(read(bank.ROOT / "eligible_train_ids.json"))
    assert len(eligible) == meta["groups"]["train"]["eligible"]
    assert sft_ids(32) == sft_ids(64)[:32] and sft_ids(64) == sft_ids(128)[:64]
    # Both starts exclude all 64 original SFT questions. No stratification by answer.
    omit = set(sft_ids(64))
    available = eligible - omit
    rows = [
        r for r in bank.lines(bank.ROOT / "train/prompts.jsonl") if r["id"] in available
    ]
    assert len(rows) == len(eligible - omit) and len(rows) >= MAXIMUM
    rng = random.Random(f"verifier-lab-v1:{SEED}:proverqa-expanded-v1:train")
    rng.shuffle(rows)
    labels = {
        y["id"]: y["verdict"] for y in bank.lines(bank.ROOT / "train/verdicts.jsonl")
    }
    for r in rows:
        r.update(dataset=DS, layout="schema", y=labels[r["id"]])
        assert set(r) == {
            "dataset",
            "world",
            "id",
            "context",
            "statement",
            "layout",
            "y",
        }
        assert r["y"] in ("True", "False", "Unknown")
    return rows


def inputs(n, k):
    assert n in GOLD and k in BUDGETS
    rows = pool()
    prefix = start(n)
    assert sft_ids(n) == read(Path(prefix["path"]) / "recipe.json")["ids"]
    assert train.GROUP == 4 and train.TEMP == 0.8 and train.LIMIT == 768
    data = rows[:k]
    assert len(data) == k and set(ids(data)).isdisjoint(sft_ids(64))
    assert not set(ids(data)).intersection(read(Path("supervision/test_ids.json")))
    spec = {
        "mode": "grpo",
        "manifest_sha256": sha(bank.ROOT / "manifest.json"),
        "dataset": DS,
        "n": n,
        "new_verdicts": k,
        "epochs": 1,
        "group": train.GROUP,
        "temperature": train.TEMP,
        "limit": train.LIMIT,
        "seed": SEED,
        "lr": LR,
        "base": train.STUDENT,
        "ad": "",
        "teacher": None,
        "start": prefix,
        "strategy": "continue_unmerged_sft_lora",
        "reward": "solver equals source verdict",
        "grpo_fol_used": 0,
        "ids": ids(data),
        "inputs_sha256": digest(data),
        "batches": batches(k),
        "steps": len(batches(k)),
        "estimator": flops.VERSION,
    }
    assert sum(spec["batches"]) == k
    return data, spec


def dev():
    prompts = curve.base.source(DS, 150, "dev")
    # Preserve the original frozen order even in a workspace with no pilot runs.
    expected = "230c6ddeed5ab1372912933d8d41ddf5ac3ceb14238a15e3e57a2bcdb811cb1f"
    plan = curve.ROOT / "plan.json"
    if plan.is_file():
        assert read(plan)["dev"] == expected
    assert digest(prompts) == expected
    return prompts


def preflight():
    rows = pool()
    prompts = dev()
    for key in ["world", "id", "context"]:
        assert len({x[key] for x in rows}) == len(rows)
        assert {x[key] for x in rows}.isdisjoint(x[key] for x in prompts)
    assert not set(ids(rows)).intersection(read(Path("supervision/test_ids.json")))
    for n in (*GOLD, 128):
        j = start(n)
        meta = read(curve.folder(n, j["step"]) / "done.json")
        assert j == meta["job"] and meta["dev"] == digest(prompts)
        assert meta["greedy"] == sha(curve.folder(n, j["step"]) / "greedy.jsonl")
    prior = []
    for k in BUDGETS:
        a, b = [inputs(n, k)[0] for n in GOLD]
        assert a == b == rows[:k]
        assert a[: len(prior)] == prior
        prior = a
    assert len(prior) == MAXIMUM
    assert len({provergen.signature(x["context"]) for x in rows}) == len(rows)
    spec = {
        "seed": SEED,
        "bank_manifest": sha(bank.ROOT / "manifest.json"),
        "excluded_sft_ids": sft_ids(64),
        "train_sha256": digest(rows),
        "training_ids": ids(rows),
        "dev_sha256": digest(prompts),
        "dev_ids": ids(prompts),
        "budgets": list(BUDGETS),
        "starts": [start(n) for n in (*GOLD, 128)],
        "jobs": [[n, k] for k in BUDGETS for n in GOLD],
    }
    path = ROOT / "design.json"
    if path.exists():
        assert read(path) == spec
    else:
        save(path, spec)
    return spec


def checked_model(path):
    base, tok = train.load(train.STUDENT, None)
    model = PeftModel.from_pretrained(base, str(path), is_trainable=True)
    saved = load_file(path / ADAPTER, device="cuda:0")
    for key, w in model.named_parameters():
        if w.requires_grad:
            assert ".lora_" in key
            val = saved.pop(key.replace(".default.", "."))
            assert w.dtype == val.dtype == torch.float32 and torch.equal(w, val)
    assert not saved and model.active_adapters == ["default"]
    layers = [m for m in model.modules() if hasattr(m, "lora_A")]
    assert len(layers) == 196 and all(
        not m.merged and not m.disable_adapters for m in layers
    )
    flops.validate_model(model, flops.STUDENT)
    return model, tok


def fit(n, k):
    data, spec = inputs(n, k)
    plan = read(ROOT / "design.json")
    assert digest(pool()) == plan["train_sha256"]
    root = dest(n, k) / "grpo"
    config = root / "config.json"
    if config.exists():
        assert read(config) == spec
    else:
        save(config, spec)
    assert not (root / "recipe.json").exists()
    torch.manual_seed(SEED)
    t0 = time.monotonic()
    done = 0
    while (root / f"step{done + 1:04d}" / "complete.json").exists():
        done += 1
    original = Path(spec["start"]["path"])
    path = root / f"step{done:04d}" if done else original
    model, tok = checked_model(path)
    opt = torch.optim.AdamW(
        [w for w in model.parameters() if w.requires_grad], lr=LR, fused=True
    )
    if done:
        state = torch.load(root / "restart.pt", map_location="cpu", weights_only=True)
        assert state["step"] == done
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["gpu"])
    else:
        torch.manual_seed(SEED)
    off = sum(spec["batches"][:done])
    for i in range(done, spec["steps"]):
        path = root / f"step{i + 1:04d}"
        path.mkdir(exist_ok=True, parents=True)
        pack = data[off : off + spec["batches"][i]]
        lr = LR * (1 - 0.8 * i / spec["steps"])
        t1 = time.monotonic()
        with (path / "samples.jsonl").open("w") as trace:
            result = train.update(model, tok, None, opt, pack, "grpo", lr, trace, i)
        torch.cuda.synchronize()
        off += len(pack)
        result.update(
            step=i + 1,
            lr=lr,
            ids=ids(pack),
            seconds=time.monotonic() - t1,
            peak_GB=torch.cuda.max_memory_allocated() / 1e9,
        )
        result["flops"] = flops.estimate("grpo", result)
        assert result["prompts"] == len(pack) * train.GROUP
        if result["updates"]:
            assert math.isfinite(result["loss"]) and math.isfinite(result["grad"])
        with torch.random.fork_rng(devices=[0]):
            model.save_pretrained(path)
        save(
            path / "recipe.json",
            {**spec, "steps": i + 1, "visits": off, "intermediate": True},
        )
        save(path / "batch.json", result)
        restart = {
            "step": i + 1,
            "optimizer": opt.state_dict(),
            "cpu": torch.get_rng_state(),
            "gpu": torch.cuda.get_rng_state(),
        }
        torch.save(restart, root / "restart.tmp")
        (root / "restart.tmp").replace(root / "restart.pt")
        save(
            path / "complete.json",
            {key: sha(path / key) for key in (ADAPTER, "batch.json", "samples.jsonl")},
        )
        print(
            n,
            k,
            "batch",
            i + 1,
            "visits",
            off,
            "mixed",
            result["variable_groups"],
            "hits",
            result["successes"],
            "time",
            round(result["seconds"], 2),
            flush=True,
        )
    assert off == k
    batches_done = [root / f"step{i + 1:04d}" for i in range(spec["steps"])]
    logs = [read(p / "batch.json") for p in batches_done]
    save(root / "train.jsonl", "".join(json.dumps(r) + "\n" for r in logs))
    save(
        root / "samples.jsonl",
        "".join((p / "samples.jsonl").read_text() for p in batches_done),
    )
    model.save_pretrained(root)
    assert sha(root / ADAPTER) == sha(batches_done[-1] / ADAPTER)
    save(
        root / "recipe.json",
        {
            **spec,
            "updates": sum(r["updates"] for r in logs),
            "stage_flops": sum(sum(r["flops"].values()) for r in logs),
        },
    )
    print("FINISHED TRAINING", n, k, round(time.monotonic() - t0, 2), flush=True)


@torch.inference_mode()
def evaluate(n, k):
    _, spec = inputs(n, k)
    root = dest(n, k)
    recipe = read(root / "grpo/recipe.json")
    assert all(recipe[x] == spec[x] for x in spec)
    prompts = dev()
    base, tok = train.load(train.STUDENT, None)
    net = weights.active(base, (root / "grpo").resolve()).requires_grad_(False).eval()
    out = root / "dev.jsonl"
    preds = weights.decode(net, tok, prompts, f"n{n} v{k}", destination=out)
    assert ids(preds) == ids(prompts)
    save(
        root / "evaluation.json",
        {
            "n": n,
            "k": k,
            "dev_sha256": digest(prompts),
            "outputs_sha256": sha(out),
            "adapter": sha(root / "grpo" / ADAPTER),
            "active": True,
            "start_sha256": spec["start"]["adapter"],
        },
    )
    print("FINISHED DEV", n, k, flush=True)


def run():
    with exclusive(SEED, False) as (check, invoke):
        plan = preflight()
        for n, k in plan["jobs"]:
            check()
            root = dest(n, k)
            if not (root / "grpo/recipe.json").exists():
                invoke("supervision.verdict_curve", "fit", n, k)
            if not (root / "evaluation.json").exists():
                invoke("supervision.verdict_curve", "eval", n, k)
        save(
            ROOT / "finished.json",
            {"jobs": plan["jobs"], "design_sha256": sha(ROOT / "design.json")},
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["run", "fit", "eval", "preflight"])
    p.add_argument("n", type=int, nargs="?")
    p.add_argument("k", type=int, nargs="?")
    p.add_argument("--seed", type=int, choices=[SEED], default=SEED)
    args = p.parse_args()
    if args.action == "run":
        run()
    elif args.action == "preflight":
        print(preflight()["jobs"])
    else:
        {"fit": fit, "eval": evaluate}[args.action](args.n, args.k)
