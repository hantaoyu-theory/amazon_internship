"""Check backward repeatability at immutable adapter weights. No optimizer or sampling."""

import itertools
import json

import torch

from . import substitution as ex
from . import substitution_rl as rl
from . import train
from .substitution_fixed_sft import ROOT, folder


def run():
    torch.cuda.set_per_process_memory_fraction(0.24)
    start = folder(73, 32)
    traces = []
    for x in (2048, 256, 512):
        path = folder(73, 32, f"v{x}")
        assert ex.read(path / "plan.json")["start"] == ex.sha(start / ex.AD)
        with (path / "rollouts.jsonl").open() as f:
            traces.append(list(map(json.loads, itertools.islice(f, 288))))
    assert traces[0][:192] == traces[1][:192] == traces[2][:192]
    assert all(ex.ids(trace) == ex.ids(traces[0]) for trace in traces)
    model, tok = ex.pilot.checked_model(start)
    model.train()
    examples = {q["id"]: q for q in ex.examples(ex.design(73), "verdict")[:256]}
    # Re-tokenized completions give representative inputs, not exact original token IDs.
    # Within each test the actual token IDs and all model weights are fixed.
    active = [
        g
        for g in itertools.batched(traces[0][96:192], 4)
        if 0 < sum(x["reward"] for x in g) < 4
    ]
    responses = [s for g in active[:1] for s in g]
    seq = [
        (
            train.tokens(tok, examples[r["id"]]),
            tok.encode(r["text"], add_special_tokens=False) + [tok.eos_token_id],
        )
        for r in responses
    ]
    assert all(
        len(a) == b["prompt_tokens"] for (a, y), b in zip(seq, responses, strict=True)
    )
    adv = train.advantages([r["reward"] for r in responses])
    shapes = [len(y) for _, y in seq]
    print(len(seq), max(len(a) + len(b) for a, b in seq), flush=True)

    def check():
        model.zero_grad(set_to_none=True)
        torch.manual_seed(73)
        lp = rl.logprobs(model, tok, seq)
        v = rl.loss(lp, lp.detach(), adv, shapes) / 96
        v.backward()
        return lp.detach(), torch.cat(
            [x.grad.flatten() for x in model.parameters() if x.requires_grad]
        )

    output = []
    for deterministic in [False, True]:
        torch.use_deterministic_algorithms(deterministic)
        first, ref = check()
        for trial in range(1, 4):
            new, grad = check()
            record = {
                "deterministic": deterministic,
                "trial": trial,
                "log_probs_equal": torch.equal(first, new),
                "gradient_equal": torch.equal(ref, grad),
                "gradient_total": ref.numel(),
                "gradient_diff": (ref != grad).sum().item(),
                "gradient_relative_l2": ((ref - grad).norm() / ref.norm()).item(),
            }
            print(record, flush=True)
            output.append(record)
    print("peak GB", torch.cuda.max_memory_allocated() / 1e9)
    ex.save(
        ROOT / "gradient_replay.json",
        {
            "start": ex.sha(start / ex.AD),
            "num_sequences": len(seq),
            "tokens": ex.digest(seq),
            "tests": output,
        },
    )


if __name__ == "__main__":
    run()
