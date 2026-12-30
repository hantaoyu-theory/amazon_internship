"""Read-only diagnostics for optimization of the clean one-epoch GRPO run."""

import argparse
import math
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from . import clean_sweep as sweep
from . import compute, train
from . import frozen_grpo as f
from . import verify_clean_models as weights
from .run_regimes import exclusive

ROOT = f.ROOT


def stages():
    rows = sweep.lines(sweep.end(1) / "train.jsonl")
    assert len(rows) == 8 and all(r["updates"] == 2 and r["grad"] > 0 for r in rows)
    return [(i, sweep.end(1) / f"step{i:04d}") for i in range(1, len(rows) + 1)]


def factors(directory):
    cfg = sweep.read(directory / "adapter_config.json")
    assert cfg["r"] == 16 and cfg["lora_alpha"] == 32 and not cfg["use_rslora"]
    saved = load_file(directory / sweep.ADAPTER, device="cpu")
    result = {}
    for k, a in saved.items():
        if k.endswith(".lora_A.weight"):
            b = saved[k.replace(".lora_A.", ".lora_B.")]
            result[k] = (a.double(), b.double() * cfg["lora_alpha"] / cfg["r"])
    assert len(result) == 196 and len(saved) == 2 * len(result)
    return result


def weight_norm(update, prev=None):
    """Frobenius norm of a LoRA update (or difference) before rounding or merging."""
    if prev is not None:
        assert update.keys() == prev.keys()
    total = 0.0
    for key, (a, b) in update.items():
        if prev is not None:
            p, q = prev[key]
            a = torch.cat([a, p])
            b = torch.cat([b, -q], dim=1)
        total += ((a @ a.T) * (b.T @ b)).sum().item()
    return math.sqrt(max(0, total))


def parameters():
    first = factors(sweep.start(1))
    second = factors(sweep.start(2))
    stats = {
        "initial_norm": weight_norm(first),
        "second_epoch_change": weight_norm(second, first),
        "second_epoch_sha": weights.sha(sweep.start(2) / sweep.ADAPTER),
        "steps": [],
    }
    rows = sweep.lines(sweep.end(1) / "train.jsonl")
    prev = None
    for j, d in stages():
        params = factors(d)
        row = rows[j - 1]
        stats["steps"].append(
            {
                "batch": j,
                "updates": 2 * j,
                "lr": row["lr"],
                "grad": row["grad"],
                "sha": weights.sha(d / sweep.ADAPTER),
                "from_start": weight_norm(params),
                "since_previous": weight_norm(params, prev),
                "mixed": row["variable_groups"],
            }
        )
        prev = params
    assert stats["steps"][-1]["sha"] == f.checkpoint_ids()["adapter"]
    stats["grpo_over_sft_change"] = (
        stats["steps"][-1]["from_start"] / stats["second_epoch_change"]
    )
    compute.save(ROOT / "parameters.json", stats)
    print(stats, flush=True)


def prepare(tok):
    prompts, refs = f.inputs()
    enc = {k: train.tokens(tok, v) for k, v in prompts.items()}

    def encode(text):
        return tok.encode(text, add_special_tokens=False) + [tok.eos_token_id]

    gold = [
        {"id": k, "split": r["split"], "y": encode(refs[k])} for k, r in prompts.items()
    ]
    assert all(tokenizer_ok(tok, r["y"]) for r in gold)
    return enc, gold


def tokenizer_ok(tok, y):
    return y[-1] == tok.eos_token_id and len(y) > 1 and y[-1] not in y[:-1]


def teacher_scores(net, tok, enc, rows, temperature, batch=8):
    """Right-padded teacher forcing. Only score completion tokens and EOS."""
    backbone = net.get_base_model() if hasattr(net, "get_base_model") else net
    results = []
    order = sorted(rows, key=lambda r: len(enc[r["id"]]) + len(r["y"]))
    for off in range(0, len(order), batch):
        pack = order[off : off + batch]
        ps = [enc[r["id"]] for r in pack]
        ys = [r["y"] for r in pack]
        inputs = [p + y[:-1] for p, y in zip(ps, ys, strict=True)]
        width = max(map(len, inputs))
        ids = torch.tensor(
            [x + [tok.pad_token_id] * (width - len(x)) for x in inputs],
            device=net.device,
        )
        hidden = backbone.model(input_ids=ids, use_cache=False).last_hidden_state
        positions = torch.cat(
            [
                hidden[j, len(p) - 1 : len(x)]
                for j, (p, x) in enumerate(zip(ps, inputs, strict=True))
            ]
        )
        labels = torch.tensor([a for y in ys for a in y], device=net.device)
        values = []
        for h, ans in zip(positions.split(512), labels.split(512), strict=True):
            z = backbone.lm_head(h).float()
            values.append(
                -torch.nn.functional.cross_entropy(
                    z / temperature, ans, reduction="none"
                )
            )
        lps = torch.cat(values)
        for r, lp in zip(pack, lps.split(list(map(len, ys))), strict=True):
            results.append(
                {k: v for k, v in r.items() if k != "y"}
                | {"tokens": len(lp), "logp": lp.double().sum().item()}
            )
    return results


@torch.inference_mode()
def probe():
    start = time.monotonic()
    ids = f.checkpoint_ids()
    params = sweep.read(ROOT / "parameters.json")
    base, tok = train.load(train.STUDENT, str(sweep.start(1)))
    enc, gold = prepare(tok)
    for j, d in [(0, None)] + stages() + [(9, sweep.start(2))]:
        assert not Path("STOP").exists()
        key = "before" if j == 0 else "sft2" if j == 9 else f"batch{j}"
        path = ROOT / "teacher" / (key + ".json")
        digest = ids["prefix"] if j == 0 else weights.sha(d / sweep.ADAPTER)
        if j == 9:
            assert digest == params["second_epoch_sha"]
        elif j:
            assert digest == params["steps"][j - 1]["sha"]
        if path.exists():
            assert sweep.read(path)["sha"] == digest
            continue
        if j == 0:
            net = base
        elif j == 9:
            net, _ = train.load(train.STUDENT, str(d))
        else:
            net = weights.active(base, d.resolve())
        net.eval().requires_grad_(False)
        scored = teacher_scores(net, tok, enc, gold, 1.0)
        assert all(math.isfinite(r["logp"]) for r in scored)
        compute.save(path, {"sha": digest, "gold": scored})
        print(
            key,
            len(scored),
            "seconds",
            round(time.monotonic() - start),
            flush=True,
        )
        del net
    assert f.checkpoint_ids() == ids


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["weights", "probe"])
    if parser.parse_args().action == "weights":
        parameters()
    else:
        with exclusive(sweep.SEED, False):
            probe()
