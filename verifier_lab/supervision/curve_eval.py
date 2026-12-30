"""Fixed development evaluations of the instrumented runs. No training inputs."""

import argparse
import gc
import json
import time

import torch
import torch.nn.functional as F

from . import train
from .benchmark import SETS, dataset, diagnostics, outcome, render, rows
from .curve_train import ARMS, ROOT, folder, original, read


def problems():
    data = []
    for ds in SETS:
        references = {r["id"]: render(r) for r in rows(ds, "dev", "fol")}
        for r in dataset(ds, "dev", 32, "eval"):
            r["layout"] = "schema"
            r["reference"] = references[r["id"]]
            data.append(r)
    assert len({x["id"] for x in data}) == 96
    return sorted(data, key=lambda r: len(r["context"]))


def split_scores(losses, sizes):
    return [
        (v.sum().item(), k) for v, k in zip(losses.split(sizes), sizes, strict=True)
    ]


@torch.inference_mode()
def reference_losses(m, t, items, prompts, batch=8):
    """Right-pad for causal attention. Score response tokens and EOS only."""
    scores = []
    for i in range(0, len(items), batch):
        pack = items[i : i + batch]
        ps = prompts[i : i + batch]
        answers = [
            t.encode(x["reference"], add_special_tokens=False) + [t.eos_token_id]
            for x in pack
        ]
        inputs = [p + y[:-1] for p, y in zip(ps, answers, strict=True)]
        width = max(map(len, inputs))
        ids = torch.tensor(
            [x + [t.pad_token_id] * (width - len(x)) for x in inputs], device=m.device
        )
        hidden = m.model(input_ids=ids, use_cache=False).last_hidden_state
        chosen = torch.cat(
            [
                hidden[j, len(p) - 1 : len(x)]
                for j, (p, x) in enumerate(zip(ps, inputs, strict=True))
            ]
        )
        labels = torch.tensor(
            [y for answer in answers for y in answer], device=m.device
        )
        losses = torch.cat(
            [
                F.cross_entropy(m.lm_head(h).float(), y, reduction="none")
                for h, y in zip(chosen.split(768), labels.split(768), strict=True)
            ]
        )
        scores.extend(split_scores(losses, list(map(len, answers))))
    return scores


def save(path, rows):
    tmp = path.with_suffix(".partial")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    tmp.replace(path)


def evaluate(path, dest, items, greedy, existing=None):
    start = time.monotonic()
    dest.mkdir(parents=True, exist_ok=True)
    loss_path = dest / "dev_nll.jsonl"
    pred_path = dest / "dev_greedy.jsonl"
    if loss_path.exists() and (not greedy or pred_path.exists()):
        return
    print("Scoring", path, dest, greedy, flush=True)
    model, t = train.load(train.STUDENT, str(path) if path else None)
    prompts = [train.tokens(t, x) for x in items]
    if not loss_path.exists():
        values = reference_losses(model, t, items, prompts)
        scores = [
            {
                "id": x["id"],
                "dataset": x["dataset"],
                "nll_sum": v,
                "tokens": k,
                "nll": v / k,
            }
            for x, (v, k) in zip(items, values, strict=True)
        ]
        save(loss_path, scores)
        print(
            "NLL",
            dest,
            {
                ds: sum(x["nll"] for x in scores if x["dataset"] == ds) / 32
                for ds in SETS
            },
            round(time.monotonic() - start, 2),
            flush=True,
        )
    if not greedy or pred_path.exists():
        return
    if existing:
        preds = read(existing / "dev.jsonl")
    else:
        preds = []
        for off in range(0, len(items), 32):
            pack = items[off : off + 32]
            ys = train.generate(model, t, prompts[off : off + 32], greedy=True)
            for x, y in zip(pack, ys, strict=True):
                txt = t.decode(y, skip_special_tokens=True)
                preds.append(
                    {
                        "id": x["id"],
                        "dataset": x["dataset"],
                        "y": x["y"],
                        "text": txt,
                        "prediction": outcome(x["dataset"], txt),
                        "tokens": len(y),
                    }
                )
    for p, x in zip(preds, items, strict=True):
        assert (p["id"], p["y"]) == (x["id"], x["y"])
        assert outcome(x["dataset"], p["text"]) == p["prediction"]
    metrics = diagnostics(preds, "dev")
    save(pred_path, preds)
    print(
        "GREEDY",
        dest,
        {ds: metrics[ds]["accuracy"] for ds in SETS},
        round(time.monotonic() - start, 2),
        flush=True,
    )


def paths(n, arm):
    root = folder(n, arm)
    obs = read(root / "observations.jsonl")
    assert (root / "complete.json").exists()
    assert len(obs) == len(read(root / "train.jsonl"))
    available = {
        int(s.name[4:]): s for s in root.glob("step*") if (s / "recipe.json").exists()
    }
    available[len(obs)] = root
    if arm == "warm":
        checkpoints = sorted(
            {
                min(available, key=lambda v: abs(v / len(obs) - i / 6))
                for i in range(1, 7)
            }
        )
    else:
        checkpoints = sorted(
            {
                min(available, key=lambda v: abs(v / len(obs) - i / 10))
                for i in range(1, 11)
            }
        )
    return [(k, available[k]) for k in checkpoints]


def scan(n, arm, items):
    root = folder(n, arm)
    log = read(root / "observations.jsonl")
    requested = paths(n, arm)
    # Use real completion percentages throughout. Never interpolate evaluation outcomes.
    greedy_steps = set()
    if arm != "warm":
        greedy_steps = {
            min((k for k, p in requested), key=lambda v: abs(v / len(log) - j / 5))
            for j in range(1, 6)
        }
    for step, path in requested:
        evaluate(
            path, root / "evaluation" / f"step{step:04d}", items, step in greedy_steps
        )
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("size", choices=[192, 768], type=int)
    parser.add_argument("arm", choices=[*ARMS, "initial", "endpoints"])
    args = parser.parse_args()
    n = args.size // 3
    items = problems()
    if args.arm == "initial":
        evaluate(None, ROOT / "base", items, False)
        p = original(n, "warm")
        evaluate(p, ROOT / f"n{n}" / "initial", items, True, p)
    elif args.arm == "endpoints":
        for arm in ARMS[1:]:
            p = original(n, arm)
            evaluate(p, ROOT / f"n{n}" / "original" / arm, items, True, p)
    else:
        scan(n, args.arm, items)


if __name__ == "__main__":
    main()
