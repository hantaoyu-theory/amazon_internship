"""Recover original rollout IDs from frozen policies and measure the GRPO objective.

No backward pass, optimizer, or weight updates. Reproduced generations must
match the saved texts and lengths before they are used for any measurement.
"""

import copy
import math
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model

from . import clean_sweep as sweep
from . import compute, train
from . import frozen_grpo as f
from . import verify_clean_models as weights
from .run_regimes import exclusive

ROOT = f.ROOT / "replay"


def zero_adapter(base):
    # Match the original RNG state after adapter initialization, before sampling.
    torch.manual_seed(sweep.SEED)
    cfg = LoraConfig(
        r=16,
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
    )
    net = get_peft_model(copy.deepcopy(base), cfg).requires_grad_(False).eval()
    bs = [x.flatten() for n, x in net.named_parameters() if "lora_B." in n]
    assert len(bs) == 196 and torch.count_nonzero(torch.cat(bs)).item() == 0
    return net


def policy(base, j, parameters):
    path = sweep.end(1) / f"step{j:04d}"
    assert weights.sha(path / sweep.ADAPTER) == parameters["steps"][j - 1]["sha"]
    with torch.random.fork_rng(devices=[0]):
        net = weights.active(base, path.resolve()).requires_grad_(False).eval()
    return net


def replay(j, old, tok, enc, trace):
    dest = ROOT / f"batch{j}.json"
    ids = [x["id"] for x in trace]
    ps = [enc[k] for k in ids]
    assert [len(p) for p in ps] == [x["prompt_tokens"] for x in trace]
    start_rng = torch.cuda.get_rng_state().tolist()
    if dest.exists():
        item = sweep.read(dest)
        assert item["rng_before"] == start_rng
        torch.cuda.set_rng_state(torch.tensor(item["rng_after"], dtype=torch.uint8))
        ys = item["responses"]
    else:
        ys = train.generate(old, tok, ps)
    texts = tok.batch_decode(ys, skip_special_tokens=True)
    for i, (x, t, y) in enumerate(zip(trace, texts, ys, strict=True)):
        assert t == x["text"] and len(y) == x["response_tokens"], (
            j,
            i,
            x["id"],
            len(y),
            x["response_tokens"],
            t[:80],
            x["text"][:80],
        )
    if not dest.exists():
        compute.save(
            dest,
            {
                "ids": ids,
                "rng_before": start_rng,
                "rng_after": torch.cuda.get_rng_state().tolist(),
                "responses": ys,
            },
        )
    return ps, ys


def objective(old, new, adv):
    """Gain in clipped per-response objective, evaluated after both updates."""
    ratio = (new - old).exp()
    score = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
    return {
        "logp_delta": (new - old).double().sum().item(),
        "per_token_delta": (new - old).double().mean().item(),
        "clipped_gain": (score - adv).double().mean().item(),
        "outside_clip": int(((ratio < 0.8) | (ratio > 1.2)).sum().item()),
    }


def logp(net, p, y):
    return train.logp(train.logits(net, p, y), y, train.TEMP)


def measure(j, trace, ps, ys, old, new, base, final):
    adv = train.advantages([x["reward"] for x in trace])
    results = []
    for i, (row, a, p, y) in enumerate(zip(trace, adv, ps, ys, strict=True)):
        if not a:
            continue
        assert (a > 0) == bool(row["reward"])
        before = logp(old, p, y)
        after = logp(new, p, y)
        prefix = before if j == 1 else logp(base, p, y)
        endpoint = after if j == 8 else logp(final, p, y)
        out = {
            "batch": j,
            "id": row["id"],
            "draw": i % 4,
            "passed": row["reward"],
            "advantage": a,
            "tokens": len(y),
        }
        for name, left, right in (("batch", before, after), ("full", prefix, endpoint)):
            for k, v in objective(left, right, a).items():
                out[f"{name}_{k}"] = v
        assert all(math.isfinite(v) for v in out.values() if isinstance(v, float))
        results.append(out)
    return results


@torch.no_grad()
def run():
    start = time.monotonic()
    hashes = f.checkpoint_ids()
    params = sweep.read(f.ROOT / "parameters.json")
    logs = sweep.lines(sweep.end(1) / "train.jsonl")
    raw = sweep.lines(sweep.end(1) / "samples.jsonl")
    assert len(logs) == 8 and len(raw) == 756
    prompts, refs = f.inputs()
    base, tok = train.load(train.STUDENT, str(sweep.start(1)))
    base.requires_grad_(False)
    enc = {k: train.tokens(tok, row) for k, row in prompts.items()}
    final = policy(base, 8, params)
    old = zero_adapter(base)
    results = []
    for j, record in enumerate(logs, 1):
        assert not Path("STOP").exists()
        trace = [x for x in raw if x["step"] == j - 1]
        assert [x["id"] for x in trace] == [k for k in record["ids"] for _ in range(4)]
        assert all(
            f.grade(x["id"], x["text"], refs) == (x["reward"], x["reason"])
            for x in trace
        )
        ps, ys = replay(j, old, tok, enc, trace)
        new = final if j == 8 else policy(base, j, params)
        rows = measure(j, trace, ps, ys, old, new, base, final)
        assert len(rows) == 4 * record["variable_groups"]
        results.extend(rows)
        print(
            "batch",
            j,
            "replayed",
            len(trace),
            "contributing",
            len(rows),
            "batch gain",
            sum(r["batch_clipped_gain"] for r in rows) / len(trace),
            "seconds",
            round(time.monotonic() - start),
            flush=True,
        )
        old = new
    assert len(results) == 308 and f.checkpoint_ids() == hashes
    compute.save(
        ROOT / "measured.json",
        {"weights": hashes, "reproduced": len(raw), "rows": results},
    )


if __name__ == "__main__":
    with exclusive(sweep.SEED, False):
        run()
