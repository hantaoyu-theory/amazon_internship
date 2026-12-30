"""Paired, inference-only measurement of the first GRPO branch on train and dev."""

import json
import time
from collections import Counter
from pathlib import Path

import torch

from . import benchmark, binary_reward, clean_run, compute, naming, train
from . import clean_sweep as sweep
from . import verify_clean_models as weights
from .run_regimes import exclusive

ROOT = sweep.ROOT / "e1" / "diagnosis"
DRAWS = 8
QUESTIONS = 24
RNG = 920231
SPLITS = ("train", "dev")
STAGES = ("before", "after")


def inputs():
    data, refs, meta = clean_run.inputs()
    dev = weights.data()
    assert len(data) == 192 and len(dev) == 96
    for key in ("id", "world", "context"):
        assert {r[key] for r in data}.isdisjoint(r[key] for r in dev)
    design = sweep.read(sweep.ROOT / "design.json")
    assert meta == design["design"]["training"]
    assert {r["id"] for r in dev} == set(design["design"]["dev_ids"])
    prompts = {}
    for split, rows in zip(SPLITS, (data, dev), strict=True):
        for r in rows:
            assert r["layout"] == "schema" and "y" not in r
            prompts[r["id"]] = {
                k: r[k] for k in ("id", "context", "statement", "dataset", "layout")
            } | {"split": split}
        assert Counter(r["dataset"] for r in rows) == dict.fromkeys(
            train.SETS, len(rows) // 3
        )
    with clean_run.cleaned():
        for ds in train.SETS:
            for row in benchmark.rows(ds, "dev", "fol"):
                if row["id"] in prompts:
                    assert row["id"] not in refs
                    refs[row["id"]] = benchmark.render(row)
    assert refs.keys() == prompts.keys()
    assert len(prompts) == 288
    return prompts, refs


def checkpoint_ids():
    evidence = sweep.read(sweep.ROOT / "e1" / "evaluation.json")
    assert evidence["active"]
    assert weights.sha(sweep.start(1) / sweep.ADAPTER) == evidence["prefix"]
    assert weights.sha(sweep.end(1) / sweep.ADAPTER) == evidence["adapter"]
    recipe = sweep.read(sweep.end(1) / "recipe.json")
    assert recipe["ad"] == str(sweep.start(1)) and recipe["base"] == train.STUDENT
    assert recipe["limit"] == train.LIMIT and recipe["temperature"] == train.TEMP
    return {k: evidence[k] for k in ("prefix", "adapter")}


def batches(prompts, enc):
    jobs = []
    for split in SPLITS:
        ids = sorted(
            (k for k, r in prompts.items() if r["split"] == split),
            key=lambda k: (len(enc[k]), k),
        )
        assert len(ids) % QUESTIONS == 0
        for offset in range(0, len(ids), QUESTIONS):
            jobs.append(
                {
                    "split": split,
                    "ids": ids[offset : offset + QUESTIONS],
                    "seed": RNG + len(jobs),
                }
            )
    return jobs


def grade(k, text, refs):
    ds = k.split(":")[0]
    return binary_reward.check(ds, refs[k], naming.clean_text(ds, text))


def pairs(job):
    return [(k, i) for k in job["ids"] for i in range(DRAWS)]


def path(j, stage):
    return ROOT / "samples" / f"{j:02d}_{stage}.jsonl"


def check_batch(records, job, stage, refs):
    assert [(r["id"], r["draw"]) for r in records] == pairs(job)
    for r in records:
        assert (
            r["stage"] == stage
            and r["seed"] == job["seed"]
            and r["split"] == job["split"]
        )
        assert 0 < len(r["tokens"]) <= train.LIMIT
        assert (r["reward"], r["reason"]) == grade(r["id"], r["text"], refs)


def sample_batch(model, tok, enc, refs, job, stage, dest):
    keys = pairs(job)
    batch = [enc[k] for k, _ in keys]
    if dest.exists():
        records = sweep.lines(dest)
    else:
        torch.manual_seed(job["seed"])
        ys = train.generate(model, tok, batch)
        texts = tok.batch_decode(ys, skip_special_tokens=True)
        records = []
        for (k, i), y, text in zip(keys, ys, texts, strict=True):
            hit, why = grade(k, text, refs)
            records.append(
                {
                    "id": k,
                    "draw": i,
                    "seed": job["seed"],
                    "stage": stage,
                    "split": job["split"],
                    "tokens": y,
                    "text": text,
                    "reward": hit,
                    "reason": why,
                }
            )
        compute.save(
            dest,
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
        )
    check_batch(records, job, stage, refs)
    return records


@torch.inference_mode()
def run():
    start = time.monotonic()
    ids = checkpoint_ids()
    prompts, refs = inputs()
    base, tok = train.load(train.STUDENT, str(sweep.start(1)))
    net = weights.active(base, sweep.end(1).resolve())
    for model in (base, net):
        model.eval().requires_grad_(False)
    enc = {k: train.tokens(tok, r) for k, r in prompts.items()}
    plan = {
        "weights": ids,
        "n": DRAWS,
        "temperature": train.TEMP,
        "top_k": 0,
        "top_p": 1.0,
        "limit": train.LIMIT,
        "reward": binary_reward.VERSION,
        "batches": batches(prompts, enc),
        "torch": str(torch.__version__),
        "policy": "active final adapter",
    }
    out = ROOT / "design.json"
    if out.exists():
        assert sweep.read(out) == plan
    else:
        compute.save(out, plan)
    files = {}
    for j, job in enumerate(plan["batches"]):
        for stage, model in zip(STAGES, (base, net), strict=True):
            assert not Path("STOP").exists()
            dest = path(j, stage)
            records = sample_batch(model, tok, enc, refs, job, stage, dest)
            files[dest.name] = weights.sha(dest)
            print(
                f"{j + 1}/{len(plan['batches'])}",
                stage,
                job["split"],
                "passed",
                sum(x["reward"] for x in records),
                "of",
                len(records),
                "longest",
                max(len(x["tokens"]) for x in records),
                "sec",
                round(time.monotonic() - start),
                "peak GB",
                round(torch.cuda.max_memory_allocated() / 1e9, 2),
                flush=True,
            )
    assert ids == checkpoint_ids()
    compute.save(ROOT / "samples.json", files)


if __name__ == "__main__":
    with exclusive(sweep.SEED, False):
        run()
