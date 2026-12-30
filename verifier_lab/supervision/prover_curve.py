"""Inference only. Reconstruct the active ProverQA policies from saved adapters."""

import gc
import math
import time
from pathlib import Path

import torch

from paper.faithfulness import solo

from . import curve_eval, train
from . import fixed_sft as fixed
from . import solo_sft as base
from . import verify_clean_models as weights
from .run_regimes import exclusive

ROOT = Path("runs/prover_curve/s73")
DS = "proverqa"
STEPS = {
    32: (88, 176, 264, 287, 310, 334, 357, 372),
    64: (44, 88, 132, 144, 155, 167, 178, 186),
    128: (22, 44, 66, 72, 78, 84, 90, 93),
}
read, save, sha = fixed.read, fixed.save, fixed.sha


def folder(n, step):
    return ROOT / f"n{n}" / f"s{step}"


def schedule(n):
    d = fixed.path(DS, n)
    audit = fixed.audit(DS, n)
    fixed.validate_output(DS, n, audit)
    batch_log = [v for stage in fixed.STAGES for v in read(d / stage / "visits.json")]
    assert len(batch_log) == STEPS[n][-1]
    assert sum(v["flops"] for v in batch_log) == audit["total_flops"]
    for i, step in enumerate(STEPS[n]):
        k = 128 // n
        stage = fixed.STAGES[int(i >= 3)]
        path = d / stage
        if i not in (2, 7):
            path /= f"epoch{(i + 1 if i < 2 else i - 2) * k}"
        spec = read(path / "recipe.json")
        prefix = str(d / "initial") if i >= 3 else ""
        assert spec["ad"] == prefix and spec["base"] == train.STUDENT
        assert spec["n"] == n and spec["seed"] == fixed.SEED
        assert step == spec["steps"] + (STEPS[n][2] if prefix else 0)
        flops = sum(v["flops"] for v in batch_log[:step])
        yield {
            "n": n,
            "step": step,
            "stage": stage,
            "path": str(path),
            "prefix": prefix,
            "adapter": sha(path / "adapter_model.safetensors"),
            "initial": audit["initial"]["adapter"] if prefix else None,
            "steps_pct": 100 * step / len(batch_log),
            "flops": flops,
            "flops_pct": 100 * flops / audit["total_flops"],
        }


@torch.inference_mode()
def run(check):
    items = base.source(DS, fixed.DEV, "dev")
    digest = base.digest(items)
    assert digest == read(fixed.ROOT / "design.json")["dev"][DS]["sha256"]
    src = solo.sources(DS)
    assert list(src) == base.ids(items)
    refs = [dict(x, reference=solo.checks.fol(src[x["id"]])) for x in items]
    jobs = [j for n in STEPS for j in schedule(n)]
    assert len({j["adapter"] for j in jobs}) == len(jobs) == 24
    plan = {
        "jobs": jobs,
        "dev": digest,
        "references": base.digest(refs),
        "seed": fixed.SEED,
        "decode_batch": 32,
        "greedy": True,
        "limit": 768,
        "nll_batch": 8,
    }
    if (ROOT / "plan.json").exists():
        assert read(ROOT / "plan.json") == plan
    else:
        save(ROOT / "plan.json", plan)
    cache = {}

    def load(job):
        ad = job["prefix"]
        if ad not in cache:
            cache[ad] = train.load(train.STUDENT, ad or None)
        prefix, t = cache[ad]
        m = weights.active(prefix, Path(job["path"]).resolve())
        return m.requires_grad_(False).eval(), t

    for j in jobs:
        check()
        n, step = j["n"], j["step"]
        d = folder(n, step)
        if step == STEPS[n][-1]:
            save(d / "greedy.jsonl", (fixed.path(DS, n) / "final.jsonl").read_text())
        loss = d / "losses.json"
        if loss.exists():
            assert read(loss)["job"] == j
            continue
        start = time.monotonic()
        m, t = load(j)
        prompts = [train.tokens(t, r) for r in items]
        scores = curve_eval.reference_losses(m.get_base_model(), t, refs, prompts)
        rows = [
            {"id": x["id"], "nll_sum": s, "tokens": k}
            for x, (s, k) in zip(items, scores, strict=True)
        ]
        assert all(k > 0 and math.isfinite(s) and s >= 0 for s, k in scores)
        avg = sum(s for s, k in scores) / sum(k for s, k in scores)
        save(loss, {"job": j, "dev": digest, "rows": rows, "nll": avg})
        print(
            "NLL",
            n,
            step,
            round(avg, 6),
            round(time.monotonic() - start, 2),
            flush=True,
        )
        del m
        gc.collect()
    for i in reversed(range(8)):
        for n in reversed(STEPS):
            check()
            step = STEPS[n][i]
            j = next(j for j in jobs if (j["n"], j["step"]) == (n, step))
            d = folder(n, step)
            path = d / "greedy.jsonl"
            if not path.exists():
                start = time.monotonic()
                m, t = load(j)
                weights.decode(m, t, items, f"n{n} s{step}", destination=path)
                del m
                gc.collect()
                print(
                    "Decoded", n, step, round(time.monotonic() - start, 1), flush=True
                )
            rows = solo.checks.lines(path)
            assert base.ids(rows) == list(src)
            meta = {
                "job": j,
                "dev": digest,
                "greedy": sha(path),
                "losses": sha(d / "losses.json"),
                "reused": i == 7,
            }
            if (d / "done.json").exists():
                assert read(d / "done.json") == meta
            else:
                save(d / "done.json", meta)
    save(
        ROOT / "finished.json",
        {"points": len(jobs), "dev": digest, "plan": sha(ROOT / "plan.json")},
    )


if __name__ == "__main__":
    with exclusive(fixed.SEED, False) as (check, _):
        run(check)
