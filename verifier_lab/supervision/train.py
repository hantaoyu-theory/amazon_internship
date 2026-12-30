"""Single-GPU pilot. SFT, group-relative policy optimization, and forward-KL OPD."""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

from generate import load

from . import flops
from .benchmark import SETS, SUPPORT, dataset, diagnostics, format_prompt, outcome

STUDENT = "models/Qwen3-1.7B"
TEACHER = "models/Qwen3-4B"
TEMP = 0.8
LIMIT = 768
GROUP = 4
BATCH = 6


def tokens(t, r, teacher=False):
    hints = []
    if teacher and "reference" in r:
        hints.append("Reference formulas available to the teacher\n" + r["reference"])
    if teacher and "y" in r:
        hints.append(
            "The correct solver verdict is "
            + r["y"]
            + ". Still translate all premises and the query."
        )
    return t.apply_chat_template(
        format_prompt(r["dataset"], r, "\n".join(hints) or None),
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def write(f, x):
    print(json.dumps(x, ensure_ascii=False), file=f, flush=True)


@torch.no_grad()
def generate(m, t, prompts, greedy=False):
    m.eval()
    n = max(map(len, prompts))
    ids = torch.tensor(
        [[t.pad_token_id] * (n - len(p)) + p for p in prompts], device=m.device
    )
    mask = torch.tensor(
        [[0] * (n - len(p)) + [1] * len(p) for p in prompts], device=m.device
    )
    z = m.generate(
        input_ids=ids,
        attention_mask=mask,
        max_new_tokens=LIMIT,
        do_sample=not greedy,
        temperature=1.0 if greedy else TEMP,
        top_k=50 if greedy else 0,
        top_p=1.0,
        use_cache=True,
        pad_token_id=t.pad_token_id,
    )
    tails = z[:, n:].tolist()
    stops = set(
        m.generation_config.eos_token_id
        if isinstance(m.generation_config.eos_token_id, list)
        else [t.eos_token_id]
    )
    return [
        seq[: next((i + 1 for i, v in enumerate(seq) if v in stops), len(seq))]
        for seq in tails
    ]


def logits(m, p, y):
    x = torch.tensor([p + y[:-1]], device=m.device)
    return m(input_ids=x, use_cache=False, logits_to_keep=len(y)).logits[0].float()


def logp(z, y, temp):
    target = torch.as_tensor(y, device=z.device)
    return -F.cross_entropy(z / temp, target, reduction="none")


def forward_kl(z, teacher, temp):
    teacher = F.log_softmax(teacher.detach() / temp, -1)
    student = F.log_softmax(z / temp, -1)
    return F.kl_div(student, teacher, reduction="batchmean", log_target=True)


def grpo_loss(z, y, adv, old, temp):
    ratio = (logp(z, y, temp) - old.detach()).exp()
    return -torch.min(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()


def advantages(rewards):
    g = torch.tensor(rewards, dtype=torch.float32).view(-1, GROUP)
    return (
        (
            (g - g.mean(1, keepdim=True))
            / (g.std(1, keepdim=True, unbiased=False) + 1e-6)
        )
        .flatten()
        .tolist()
    )


def apply(m, opt, lr):
    grad = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
    for group in opt.param_groups:
        group["lr"] = lr
    opt.step()
    opt.zero_grad(set_to_none=True)
    return grad.item()


def update(m, t, teacher, opt, pack, mode, lr, trace, step, observer=None):
    # No dropout. Per-sample gradients are accumulated to avoid storing six full vocabulary tables.
    k = GROUP if mode == "grpo" else 1
    batch = [r for r in pack for _ in range(k)]
    prompts = [tokens(t, r) for r in batch]
    if mode in ("sft", "warm"):
        ys = [
            t.encode(r["reference"], add_special_tokens=False) + [t.eos_token_id]
            for r in batch
        ]
    else:
        ys = (
            observer.rollout(m, t, prompts)
            if observer is not None
            else generate(m, t, prompts)
        )
    stats = {
        "tokens": sum(map(len, ys)),
        "prompts": len(prompts),
        "input_tokens": sum(map(len, prompts)),
        "teacher_tokens": 0,
        "updates": 0,
        "rollout_tokens": 0 if mode in ("warm", "sft") else sum(map(len, ys)),
    }
    binary_fol = getattr(observer, "binary_fol", None) if mode == "grpo" else None
    if mode not in ("sft", "warm"):
        texts = t.batch_decode(ys, skip_special_tokens=True)
        if binary_fol is not None:
            # No access to verdicts, even for training diagnostics.
            assert all("y" not in r and "reference" not in r for r in batch)
            grades = [binary_fol(r, text) for r, text in zip(batch, texts, strict=True)]
            rewards = [reward for reward, _ in grades]
            assert all(reward in (0, 1) for reward in rewards)
            details = [{"reward": reward, "reason": why} for reward, why in grades]
            stats["reward_sum"] = sum(rewards)
        else:
            preds = [outcome(r["dataset"], txt) for r, txt in zip(batch, texts)]
            details = [{"prediction": pred} for pred in preds]
            stats["valid"] = sum(x in ("True", "False", "Unknown") for x in preds)
        for r, txt, detail, p, y in zip(batch, texts, details, prompts, ys, strict=True):
            write(
                trace,
                {
                    "id": r["id"],
                    "step": step,
                    "text": txt,
                    **detail,
                    "prompt_tokens": len(p),
                    "response_tokens": len(y),
                },
            )
    if mode == "grpo":
        if binary_fol is None:
            hits = [int(pred == r["y"]) for pred, r in zip(preds, batch)]
            rewards = hits
            stats["successes"] = sum(hits)
            grade = getattr(observer, "grade", None)
            if grade is not None:
                rewards = grade(batch, texts, preds)
                assert len(rewards) == len(hits)
                stats["reward_sum"] = sum(rewards)
        adv = advantages(rewards)
        stats.update(
            variable_groups=sum(
                any(adv[i : i + GROUP]) for i in range(0, len(adv), GROUP)
            ),
        )
        stats["mixed_positions"] = sum(
            len(p) + len(y) - 1 for p, y, a in zip(prompts, ys, adv) if a
        )
        stats["mixed_responses"] = sum(len(y) for y, a in zip(ys, adv) if a)
        if not any(adv):
            return stats
        with torch.no_grad():
            old = [
                logp(logits(m, p, y), y, TEMP) if a else None
                for p, y, a in zip(prompts, ys, adv)
            ]
    m.train()
    for inner in range(2 if mode == "grpo" else 1):
        total = 0.0
        for i, (r, p, y) in enumerate(zip(batch, prompts, ys)):
            if mode == "grpo" and not adv[i]:
                continue
            if mode.startswith("opd"):
                tp = tokens(t, r, teacher=True)
                stats["teacher_tokens"] += len(tp) + len(y) - 1
                with torch.no_grad():
                    teacher_z = logits(teacher, tp, y)
            z = logits(m, p, y)
            if mode in ("warm", "sft"):
                loss = -logp(z, y, 1.0).mean()
            elif mode == "grpo":
                loss = grpo_loss(z, y, adv[i], old[i], TEMP)
            else:
                loss = forward_kl(z, teacher_z, TEMP)
                del teacher_z
            (loss / len(batch)).backward()
            value = loss.detach().item()
            total += value / len(batch)
            if observer is not None:
                observer.example(r, inner, value, len(y))
            del loss, z
        stats.update(grad=apply(m, opt, lr), loss=total, updates=stats["updates"] + 1)
    return stats


def balanced_epoch(data, seed, epoch):
    # Preserve equal dataset counts, even when the clock cuts the last pass short.
    groups = [[r for r in data if r["dataset"] == ds] for ds in SETS]
    rng = random.Random(f"timed:{seed}:{epoch}")
    for group in groups:
        rng.shuffle(group)
    return [r for triple in zip(*groups, strict=True) for r in triple]


def stop_timed(seconds, elapsed, durations, seen, size):
    # A full pass is required. Round to the nearest expected batch boundary.
    recent = durations[-4:]
    return seen >= size and elapsed + 0.5 * sum(recent) / len(recent) >= seconds


def solo_batch_size(rows, costs, remaining):
    """Gold lengths are known. Stop at the closest example in this order."""
    for i, row in enumerate(rows):
        cost = costs[row["id"]]
        if 2 * remaining < cost:
            return i
        remaining -= cost
    return len(rows)


def fit(
    mode,
    n,
    seed,
    root,
    ad,
    lr,
    *,
    data=None,
    passes=None,
    metadata=None,
    batch_size=BATCH,
    seconds=None,
    flop_budget=None,
    observer=None,
    already_covered=False,
    solo_costs=None,
    solo_batches=None,
):
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    m, t = load(STUDENT, ad)
    teacher = None
    if mode.startswith("opd"):
        teacher, tt = load(TEACHER)
        assert (
            t.get_vocab() == tt.get_vocab()
            and m.config.vocab_size == teacher.config.vocab_size
        )
        teacher.requires_grad_(False).eval()
    torch.manual_seed(seed)
    net = get_peft_model(
        m,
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
    if flop_budget is not None:
        assert seconds is None and flop_budget > 0
        flops.validate_model(net, flops.STUDENT)
        if teacher is not None:
            flops.validate_model(teacher, flops.TEACHER)
    opt = torch.optim.AdamW(
        [w for w in net.parameters() if w.requires_grad], lr=lr, fused=True
    )
    if data is None:
        sets = [
            dataset(ds, "train", n, mode, seed, 0 if mode == "warm" else SUPPORT)
            for ds in SETS
        ]
        data = [e for group in zip(*sets, strict=True) for e in group]
    assert data
    epochs = passes or (3 if mode == "warm" else 1)
    steps = math.ceil(len(data) / batch_size) * epochs
    budgeted = seconds is not None or flop_budget is not None
    if budgeted:
        assert (seconds is None or seconds > 0) and passes is None
        if solo_costs is None:
            assert len(data) % batch_size == 0 and batch_size % len(SETS) == 0
        else:
            assert mode == "sft" and flop_budget >= sum(solo_costs.values())
            assert {r["id"] for r in data} == solo_costs.keys()
            assert len({r["dataset"] for r in data}) == 1
        epochs = steps = None
    if solo_batches is not None:
        assert seconds is None and len({r["dataset"] for r in data}) == 1
        assert min(solo_batches) > 0 and max(solo_batches) <= batch_size
        if mode == "warm":
            assert not budgeted and sum(solo_batches) == epochs * len(data)
            steps = len(solo_batches)
        else:
            assert mode == "sft" and flop_budget and solo_costs
    recipe = {
        "base": STUDENT,
        "teacher": TEACHER if teacher else None,
        "ad": ad,
        "mode": mode,
        "n": n,
        "seed": seed,
        "lr": lr,
        "epochs": epochs,
        "steps": steps,
        "batch": batch_size,
        "temperature": TEMP,
        "limit": LIMIT,
        "group": GROUP if mode == "grpo" else 1,
        "ids": [e["id"] for e in data],
    }
    if seconds is not None:
        recipe["stage_target_seconds"] = seconds
    if flop_budget is not None:
        recipe.update(stage_target_flops=flop_budget, estimator=flops.VERSION)
    if already_covered:
        # An earlier stage trained on every question in this pool.
        assert ad and flop_budget and mode == "grpo"
        recipe["min_visits"] = 1
    if metadata is not None:
        recipe["experiment"] = metadata
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(recipe, indent=2))
    with (
        (root / "train.jsonl").open("w") as f,
        (root / "samples.jsonl").open("w") as trace,
    ):
        step = epoch = visits = spent = 0
        durations = []
        elapsed = 0.0
        done = False
        while not done and (epochs is None or epoch < epochs):
            order = data
            if solo_costs is not None:
                order = data.copy()
                random.Random(f"timed:{seed}:{epoch}").shuffle(order)
            elif budgeted:
                order = balanced_epoch(data, seed, epoch)
            elif mode == "warm":
                random.Random(seed + epoch).shuffle(data)
            off = 0
            while off < len(data):
                count = batch_size
                if solo_batches is not None:
                    if step == len(solo_batches):
                        done = True
                        break
                    count = solo_batches[step]
                    assert off + count <= len(data)
                if flop_budget is not None:
                    if solo_costs is not None:
                        allowed = solo_batch_size(
                            order[off : off + count],
                            solo_costs,
                            flop_budget - spent,
                        )
                        if solo_batches is not None:
                            assert allowed == count
                        count = allowed
                    else:
                        count = flops.batch_count(
                            flop_budget - spent,
                            spent,
                            visits,
                            recipe.get("min_visits", len(data)),
                            len(data) - off,
                            batch_size,
                        )
                    if count == 0:
                        done = True
                        break
                    fraction = min(spent / flop_budget, 1.0)
                elif seconds is not None:
                    fraction = min(elapsed / seconds, 1.0)
                else:
                    fraction = step / steps
                pack = order[off : off + count]
                start = time.perf_counter()
                rate = lr * (1 - 0.8 * fraction)
                report = update(
                    net, t, teacher, opt, pack, mode, rate, trace, step, observer
                )
                step += 1
                off += len(pack)
                visits += len(pack)
                if solo_batches is not None:
                    report.update(ids=[r["id"] for r in pack], lr=rate)
                if budgeted:
                    torch.cuda.synchronize()
                    durations.append(time.perf_counter() - start)
                    report.update(ids=[r["id"] for r in pack], lr=rate)
                if flop_budget is not None:
                    breakdown = flops.estimate(mode, report)
                    if solo_costs is not None:
                        assert sum(breakdown.values()) == sum(
                            solo_costs[r["id"]] for r in pack
                        )
                    spent += sum(breakdown.values())
                    report.update(flops=breakdown, cumulative_stage_flops=spent)
                elapsed = time.perf_counter() - t0
                report.update(
                    step=step,
                    seconds=round(elapsed, 2),
                    peak_GB=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                )
                write(f, report)
                if observer is not None:
                    observer.batch(net, opt, pack, report, recipe)
                print({k: v for k, v in report.items() if k != "ids"}, flush=True)
                if seconds is not None and stop_timed(
                    seconds, elapsed, durations, visits, len(data)
                ):
                    done = True
                    break
            epoch += 1
        if solo_batches is not None:
            assert visits == sum(solo_batches) and step == len(solo_batches)
        if budgeted:
            recipe.update(steps=step, epochs=visits / len(data))
        if flop_budget is not None:
            recipe["stage_flops"] = spent
    net.save_pretrained(root)
    (root / "recipe.json").write_text(json.dumps(recipe, indent=2))


def evaluate(root, split, n, *, base=False, layout=False):
    root.mkdir(parents=True, exist_ok=True)
    m, t = load(STUDENT, None if base else str(root))
    rows = []
    data = [x for ds in SETS for x in dataset(ds, split, n, "eval")]
    if layout:
        for x in data:
            x["layout"] = layout
    data.sort(key=lambda r: len(r["context"]))
    with (root / f"{split}.jsonl").open("w") as f:
        for off in range(0, len(data), 32):
            batch = data[off : off + 32]
            ys = generate(m, t, [tokens(t, r) for r in batch], greedy=True)
            for x, y in zip(batch, ys):
                txt = t.decode(y, skip_special_tokens=True)
                row = {
                    "id": x["id"],
                    "dataset": x["dataset"],
                    "y": x["y"],
                    "prediction": outcome(x["dataset"], txt),
                    "text": txt,
                    "tokens": len(y),
                }
                write(f, row)
                rows.append(row)
    if split == "test":
        assert sorted(x["id"] for x in rows) == sorted(
            json.loads(Path("supervision/test_ids.json").read_text())
        )
    out = diagnostics(rows, split)
    (root / f"{split}.structure.json").write_text(
        json.dumps({x["id"]: x["structure"] for x in rows})
    )
    (root / f"{split}.metrics.json").write_text(json.dumps(out, indent=2))
    print(out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "mode", choices=["warm", "sft", "grpo", "opd", "opd_gold", "opd_verdict"]
    )
    p.add_argument("--seed", type=int, default=73)
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--evaluate", choices=["dev", "test"])
    p.add_argument("--eval-n", type=int, default=32)
    args = p.parse_args()
    folder = Path(f"runs/fol/s{args.seed}")
    mode = args.mode
    root = folder / ("warm" if mode == "warm" else mode + str(args.n))
    if args.evaluate:
        evaluate(root, args.evaluate, 300 if args.evaluate == "test" else args.eval_n)
    elif not (root / "recipe.json").exists():
        fit(
            mode,
            SUPPORT if mode == "warm" else args.n,
            args.seed,
            root,
            "" if mode == "warm" else str(folder / "warm"),
            {"warm": 0.00016, "sft": 0.00006, "grpo": 0.000005}.get(mode, 0.00002),
        )
