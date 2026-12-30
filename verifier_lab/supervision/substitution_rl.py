"""Verdict-only GRPO and common greedy development evaluation for the substitution study."""

import argparse
import json
import random
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from . import flops, train
from . import verdict_curve as pilot
from .run_regimes import exclusive
from .substitution import (
    AD,
    GOLD,
    SEEDS,
    design,
    digest,
    examples,
    fit,
    folder,
    ids,
    lines,
    read,
    save,
    sha,
)
from .substitution_decode import Decoder


def logprobs(m, tok, pairs):
    # Right padding and causal attention. Score response tokens only.
    seq = [p + y[:-1] for p, y in pairs]
    length = max(map(len, seq))
    x = torch.tensor(
        [a + [tok.pad_token_id] * (length - len(a)) for a in seq], device=m.device
    )
    base = m.get_base_model()
    h = base.model(input_ids=x, use_cache=False).last_hidden_state
    pos = torch.tensor(
        [
            i * length + len(p) - 1 + j
            for i, (p, y) in enumerate(pairs)
            for j in range(len(y))
        ],
        device=m.device,
    )
    logits = base.lm_head(h.flatten(0, 1).index_select(0, pos)).float()
    return train.logp(logits, [v for p, y in pairs for v in y], train.TEMP)


def chunks(pairs):
    chunk = []
    for i in sorted(range(len(pairs)), key=lambda i: sum(map(len, pairs[i]))):
        if (len(chunk) + 1) * sum(map(len, pairs[i])) > 6000:
            yield chunk
            chunk = []
        chunk.append(i)
    if chunk:
        yield chunk


def loss(lp, old, advs, lengths):
    ratio = (lp - old.detach()).exp()
    adv = torch.tensor(
        [a for a, l in zip(advs, lengths) for _ in range(l)], device=lp.device
    )
    obj = -torch.min(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
    return sum(v.mean() for v in obj.split(lengths))


def update(d, opt, rows, rate, step, trace):
    tok, net = d.tok, d.net
    k = train.GROUP
    p = [train.tokens(tok, r) for r in rows]
    prompts = [x for x in p for _ in range(k)]
    ys = d.generate(p, k)
    texts = tok.batch_decode(ys, skip_special_tokens=True)
    pred = [train.outcome("proverqa", text) for text in texts]
    hits = []
    for j, (raw, ans, seq) in enumerate(zip(texts, pred, ys, strict=True)):
        row = rows[j // k]
        hit = int(ans == row["y"])
        hits.append(hit)
        train.write(
            trace,
            {
                "step": step,
                "id": row["id"],
                "text": raw,
                "prediction": ans,
                "reward": hit,
                "prompt_tokens": len(prompts[j]),
                "response_tokens": len(seq),
            },
        )
    adv = train.advantages(hits)
    use = [i for i, a in enumerate(adv) if a]
    pairs = [(prompts[i], ys[i]) for i in use]
    stats = {
        "tokens": sum(map(len, ys)),
        "rollout_tokens": sum(map(len, ys)),
        "input_tokens": sum(map(len, prompts)),
        "prompts": len(ys),
        "teacher_tokens": 0,
        "variable_groups": len(use) // k,
        "updates": 0,
        "valid": sum(a in ("True", "False", "Unknown") for a in pred),
        "successes": sum(hits),
        "mixed_positions": sum(len(p) + len(y) - 1 for p, y in pairs),
        "mixed_responses": sum(len(y) for p, y in pairs),
        "step": step,
        "lr": rate,
        "ids": ids(rows),
    }
    if use:
        net.train()
        old = {}
        for inner in range(2):
            total = 0.0
            for i, ch in enumerate(chunks(pairs)):
                z = logprobs(net, tok, [pairs[j] for j in ch])
                # With zero dropout, the first forward is the old policy.
                if inner == 0:
                    old[i] = z.detach()
                l = loss(
                    z, old[i], [adv[use[j]] for j in ch], [len(pairs[j][1]) for j in ch]
                ) / len(ys)
                l.backward()
                total += l.detach().item()
                del l, z
            stats.update(
                updates=inner + 1, grad=train.apply(net, opt, rate), loss=total
            )
    costs = flops.estimate("grpo", stats)
    costs["old_policy"] = 0
    stats.update(flops=costs)
    return stats


@torch.no_grad()
def restore(d, path):
    weights = load_file(path / AD, device="cuda:0")
    active = []
    for k, w in d.net.named_parameters():
        if w.requires_grad:
            v = weights.pop(k.replace(".default.", "."))
            assert ".lora_" in k and w.dtype == v.dtype == torch.float32
            w.copy_(v)
            active.append((w == v).all())
    assert not weights and len(active) == 392 and torch.stack(active).all().item()
    assert d.net.active_adapters == ["default"] and all(
        not m.merged and not m.disable_adapters
        for m in d.net.modules()
        if hasattr(m, "lora_A")
    )


def evaluate(d, path, dev):
    key = sha(path / AD)
    assert key == read(path / "done.json")["adapter"]
    out = path / "dev.jsonl"
    done = path / "evaluation.json"
    if done.is_file():
        assert read(done) == {"outputs": sha(out), "dev": digest(dev), "adapter": key}
        return
    print(time.ctime(), "evaluating", path, flush=True)
    restore(d, path)
    pairs = sorted(
        [(train.tokens(d.tok, r), i) for i, r in enumerate(dev)],
        key=lambda a: len(a[0]),
    )
    results = [None] * len(dev)
    for j in range(0, len(pairs), d.b):
        batch = pairs[j : j + d.b]
        ys = d.generate([p for p, i in batch], greedy=True)
        texts = d.tok.batch_decode(ys, skip_special_tokens=True)
        for (_, i), seq, txt in zip(batch, ys, texts, strict=True):
            results[i] = {
                "id": dev[i]["id"],
                "tokens": len(seq),
                "text": txt,
                "prediction": train.outcome("proverqa", txt),
            }
    assert ids(results) == ids(dev)
    save(out, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results))
    save(done, {"outputs": sha(out), "dev": digest(dev), "adapter": key})
    labels = {
        r["id"]: r["verdict"]
        for r in lines(Path("data/proverqa_expanded_v1/dev/verdicts.jsonl"))
    }
    print(
        time.ctime(),
        "scored",
        path,
        sum(r["prediction"] == labels[r["id"]] for r in results),
        flush=True,
    )


def validate(d, spec):
    # Numerical parity with reference GRPO at ratio 1 and outside the clip interval.
    data = examples(spec, "gold")[:4]
    m, t = d.net, d.tok
    pairs = [
        (
            train.tokens(t, r),
            t.encode(r["reference"], add_special_tokens=False) + [t.eos_token_id],
        )
        for r in data
    ]
    with torch.no_grad():
        lp = logprobs(m, t, pairs)
        ref = torch.cat(
            [train.logp(train.logits(m, p, y), y, train.TEMP) for p, y in pairs]
        )
        delta = (lp - ref).abs().mean().item()
        assert delta < 0.05, delta
    lengths = [len(y) for p, y in pairs]
    adv = train.advantages([1, 0, 1, 1])
    z = lp.clone().requires_grad_()
    old = lp + torch.linspace(-0.5, 0.5, len(lp), device=m.device)
    objective = loss(z, old, adv, lengths)
    ratio = (z - old).exp()
    target = -sum(
        torch.min(a * r, a * r.clamp(0.8, 1.2)).mean()
        for r, a in zip(ratio.split(lengths), adv)
    )
    assert torch.allclose(objective, target) and torch.allclose(
        torch.autograd.grad(objective, z)[0], torch.autograd.grad(target, z)[0]
    )
    print(
        time.ctime(),
        "GRPO check mean absolute logp difference",
        delta,
        "clip and gradient verified",
        flush=True,
    )


def data_for(seed, kind, verdict):
    if kind == "repeat":
        data = verdict[:256]
        for rep in range(1, 4):
            extra = verdict[:256]
            random.Random(f"substitution-v1:{seed}:repeat:{rep}").shuffle(extra)
            data += extra
        return data
    assert kind.startswith("v")
    count = int(kind[1:])
    if not 0 < count <= 2048:
        raise ValueError("Fresh verdict budget must be in [1, 2048]")
    return verdict[:count]


def run(d, seed, n, kind, spec, verdict, dev, check):
    path = folder(seed, n, kind)
    base = folder(seed, n)
    start = read(base / "done.json")["adapter"]
    assert start == sha(base / AD)
    data = data_for(seed, kind, verdict)
    sizes = pilot.batches(len(data))
    assert sum(sizes) == len(data)
    recipe = {
        "mode": "grpo",
        "reward": "verdict",
        "n": n,
        "seed": seed,
        "start": start,
        "design": digest(spec),
        "data": digest(data),
        "lr": pilot.LR,
        "group": train.GROUP,
        "temperature": train.TEMP,
        "limit": train.LIMIT,
        "visits": len(data),
        "unique": len(set(ids(data))),
        "steps": len(sizes),
        "batches": sizes,
        "ids": ids(data),
    }
    assert (
        train.TEMP == 0.8
        and train.GROUP == 4
        and train.LIMIT == 768
        and pilot.LR == 1e-4
    )
    if (path / "done.json").exists():
        done = read(path / "done.json")
        assert read(path / "recipe.json") == recipe
        assert (
            done["adapter"] == sha(path / AD)
            and done["train"] == sha(path / "train.jsonl")
            and done["rollouts"] == sha(path / "rollouts.jsonl")
        )
        return evaluate(d, path, dev)
    print(time.ctime(), "GRPO", path, len(sizes), "batches", flush=True)
    save(path / "recipe.json", recipe)
    restore(d, base)
    net = d.net
    opt = torch.optim.AdamW(
        [p for p in net.parameters() if p.requires_grad], lr=pilot.LR, fused=True
    )
    torch.manual_seed(seed)
    offset = updates = spent = 0
    tic = time.monotonic()
    with (
        (path / "train.jsonl").open("w") as log,
        (path / "rollouts.jsonl").open("w") as trace,
    ):
        for i, size in enumerate(sizes):
            check()
            rate = pilot.LR * (1 - 0.8 * i / len(sizes))
            before = time.monotonic()
            stats = update(d, opt, data[offset : offset + size], rate, i, trace)
            offset += size
            updates += stats["updates"]
            spent += sum(stats["flops"].values())
            train.write(
                log,
                dict(
                    stats, cumulative_stage_flops=spent, seconds=time.monotonic() - tic
                ),
            )
            print(
                time.ctime(),
                path,
                i + 1,
                offset,
                stats["successes"],
                stats["variable_groups"],
                stats.get("grad"),
                round(time.monotonic() - before, 2),
                flush=True,
            )
    assert offset == len(data)
    net.save_pretrained(path)
    end = sha(path / AD)
    assert updates and end != start
    save(
        path / "done.json",
        {
            "adapter": end,
            "train": sha(path / "train.jsonl"),
            "rollouts": sha(path / "rollouts.jsonl"),
            "updates": updates,
            "stage_flops": spent,
        },
    )
    evaluate(d, path, dev)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--seed", type=int, choices=SEEDS, default=73)
    a.add_argument("--sizes", type=int, nargs="+", choices=GOLD, default=GOLD)
    a.add_argument("--jobs", nargs="*")
    a.add_argument("--wait", action="store_true")
    args = a.parse_args()
    seed = args.seed
    jobs = (
        args.jobs
        if args.jobs is not None
        else [f"{n}.v{x}" for x in (256, 512, 1024, 2048) for n in GOLD[:-1]]
        + ["32.repeat", "64.repeat"]
    )
    if args.wait:
        while (
            not (folder(73, 512) / "done.json").exists() and not Path("STOP").exists()
        ):
            time.sleep(2)
        time.sleep(3)
    with exclusive(seed, False) as (check, _):
        spec = design(seed)
        for n in args.sizes:
            check()
            fit(seed, n, spec)
        dev = pilot.dev()
        verdict = examples(spec, "verdict")
        net, tok = pilot.checked_model(folder(seed, args.sizes[0]))
        d = Decoder(net, tok)
        validate(d, spec)
        for n in args.sizes:
            check()
            evaluate(d, folder(seed, n), dev)
        for job in jobs:
            check()
            ns, kind = job.split(".")
            assert int(ns) in args.sizes
            run(d, seed, int(ns), kind, spec, verdict, dev, check)
        print(time.ctime(), "finished", seed, jobs, flush=True)


if __name__ == "__main__":
    main()
