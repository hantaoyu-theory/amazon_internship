"""Replay score and reward arithmetic, training budgets, identities and common control prefixes."""

import math
import random
from collections import Counter, defaultdict
from functools import lru_cache

import torch
from safetensors.torch import load_file

from supervision import audit, benchmark, flops
from supervision import substitution as exp
from supervision import substitution_matched as fixed

from .binary import export_csv
from .substitution_paths import FIXED, ROOT, folder

read, sha, lines = exp.read, exp.sha, exp.lines
DS = "proverqa"


def training_windows(seed, n, arm, rows, trace):
    """Group whole batches by their midpoint on the measured compute axis."""
    total = rows[-1]["cumulative_stage_flops"]
    windows = defaultdict(Counter)
    offset = previous = 0
    for row in rows:
        end = row["cumulative_stage_flops"]
        tenth = (previous + end) * 5 // total
        a = windows[tenth]
        batch = trace[offset : offset + row["prompts"]]
        assert len(batch) == row["prompts"] == 4 * len(row["ids"])
        a.update(
            batches=1,
            visits=len(row["ids"]),
            samples=len(batch),
            mixed=row["variable_groups"],
            updates=row["updates"],
            successes=row["successes"],
            tokens=row["tokens"],
            flops=end - previous,
        )
        for r in batch:
            a[r["prediction"]] += 1
            if r["prediction"] != "Invalid":
                ps, query = benchmark.decode(r["text"])
                a["copies"] += int(query in ps)
        offset += len(batch)
        previous = end
    assert previous == total and offset == len(trace)
    for tenth, a in sorted(windows.items()):
        assert 0 <= tenth < 10
        yield {
            "seed": seed,
            "m": n,
            "arm": arm,
            "percent_start": 10 * tenth,
            "percent_end": 10 * (tenth + 1),
            "flops": a["flops"],
            "batches": a["batches"],
            "visits": a["visits"],
            "samples": a["samples"],
            "updates": a["updates"],
            "mixed_groups": a["mixed"],
            "mean_reward": a["successes"] / a["samples"],
            "mean_tokens": a["tokens"] / a["samples"],
            "valid_exact_query_copies": a["copies"],
            **{
                k: a[k] for k in ("True", "False", "Unknown", "Invalid", "Inconsistent")
            },
        }


def check_run(seed, n, path, spec, verdicts, windows=None):
    base = folder(seed, n)
    spec_hash = exp.digest(spec)
    recipe = read(path / "recipe.json")
    done = read(path / "done.json")
    rows = lines(path / "train.jsonl")
    arm = path.name
    assert done["adapter"] == sha(path / exp.AD) and done["train"] == sha(
        path / "train.jsonl"
    )
    assert recipe["seed"] == seed and recipe["n"] == n and recipe["design"] == spec_hash
    assert len(rows) == recipe["steps"]
    updates = mixed = rollouts = flop = 0
    visited = []
    first = None
    if FIXED:
        budget = fixed.C if arm == "sft" else fixed.R
        tolerance = fixed.SFT_TOLERANCE if arm == "sft" else fixed.RL_TOLERANCE
        assert recipe["version"] == fixed.VERSION and recipe["target_flops"] == budget
        assert abs(done["stage_flops"] / budget - 1) <= tolerance
        assert recipe["batches"] == [len(r["ids"]) for r in rows]
    if arm == "sft":
        expected = spec["gold"][:n]
        assert recipe["ids"] == expected
        if FIXED:
            design = read(ROOT / f"s{seed}" / "design.json")
            assert design["sft"][str(n)] == recipe
            assert recipe["epochs"] == recipe["visits"] / n
            assert all(5 <= k <= 6 for k in recipe["batches"])
        else:
            assert recipe["epochs"] == max(2, 256 // n)
        assert recipe["data"] == exp.digest(exp.examples(spec, "gold")[:n])
        stream = []
        for e in range(math.ceil(recipe["epochs"])):
            random.Random(seed + e).shuffle(expected)
            stream += expected
        if FIXED:
            stream = stream[: recipe["visits"]]
            assert exp.digest(stream) == recipe["stream"]
            assert sum(design["costs"][uid] for uid in stream) == done["stage_flops"]
        delta = None
    else:
        assert recipe["start"] == sha(base / exp.AD) and recipe["reward"] == "verdict"
        assert (
            recipe["lr"] == 0.0001
            and recipe["limit"] == 768
            and recipe["group"] == 4
            and recipe["temperature"] == 0.8
        )
        assert done["rollouts"] == sha(path / "rollouts.jsonl")
        stream = recipe["ids"]
        if FIXED:
            x = int(arm[1:])
            assert x in (*fixed.GRID, *fixed.MIDPOINTS) and x == recipe["unique"]
            expected = spec["verdict"][:x]
            assert stream[:x] == expected and set(expected) == set(stream)
            for offset in range(x, len(stream), x):
                part = expected.copy()
                random.Random(f"substitution-v1:{seed}:repeat:{offset // x}").shuffle(
                    part
                )
                assert stream[offset : offset + x] == part[: len(stream) - offset]
            assert recipe["epochs"] == len(stream) / x
            assert recipe["pool"] == exp.digest([verdicts[u] for u in expected])
        elif arm == "repeat":
            expected = spec["verdict"][:256]
            assert len(stream) == 1024 and stream[:256] == expected
            for j in range(4):
                assert sorted(stream[j * 256 : j * 256 + 256]) == sorted(expected)
        else:
            assert stream == spec["verdict"][: int(arm[1:])]
        assert set(stream).isdisjoint(spec["gold"])
        assert exp.digest([verdicts[u] for u in stream]) == recipe["data"]
        assert len(set(stream)) == recipe["unique"] and len(stream) == recipe["visits"]
        trace = lines(path / "rollouts.jsonl")
        assert len(trace) == len(stream) * 4
        first = exp.digest(trace[:1024])
        old = load_file(base / exp.AD)
        new = load_file(path / exp.AD)
        assert new.keys() == old.keys() and len(old) == 392
        assert all(v.dtype == torch.float32 for v in [*old.values(), *new.values()])
        delta = math.sqrt(sum(float((new[k] - old[k]).square().sum()) for k in old))
        assert delta > 0 and math.isfinite(delta)
    for step, row in enumerate(rows):
        visited += row["ids"]
        assert row["teacher_tokens"] == 0
        if arm == "sft":
            assert (
                row["step"] == step + 1
                and row["updates"] == 1
                and row["lr"] == 0.00016 * (1 - 0.8 * step / (1.5 * len(rows)))
            )
            cost = flops.estimate("warm", row)
        else:
            assert row["step"] == step
            if FIXED:
                assert row["lr"] == 0.0001 * (1 - 0.8 * flop / fixed.R)
                assert len(row["ids"]) == fixed.next_batch(flop, rollouts // 4, x)
            else:
                assert row["lr"] == 0.0001 * (1 - 0.8 * step / len(rows))
                assert len(row["ids"]) == min(
                    16 if step == 0 else 24, len(stream) - rollouts // 4
                )
            tr = trace[rollouts : rollouts + row["prompts"]]
            assert len(tr) == 4 * len(row["ids"])
            rewards = []
            for i, s in enumerate(tr):
                assert s["id"] == row["ids"][i // 4] and s["step"] == step
                pred = benchmark.outcome(DS, s["text"])
                assert pred == s["prediction"]
                reward = int(pred == verdicts[s["id"]]["y"])
                assert reward == s["reward"]
                rewards.append(reward)
            varying = [
                i for i in range(0, len(tr), 4) if 0 < sum(rewards[i : i + 4]) < 4
            ]
            active = [s for i in varying for s in tr[i : i + 4]]
            assert sum(rewards) == row["successes"] and row["variable_groups"] == len(
                varying
            )
            assert row["updates"] == (2 if varying else 0)
            assert row["input_tokens"] == sum(s["prompt_tokens"] for s in tr)
            assert row["tokens"] == sum(s["response_tokens"] for s in tr)
            assert row["mixed_responses"] == sum(s["response_tokens"] for s in active)
            assert row["mixed_positions"] == sum(
                s["response_tokens"] + s["prompt_tokens"] - 1 for s in active
            )
            cost = flops.estimate("grpo", row)
            cost["old_policy"] = 0
            mixed += len(varying)
            rollouts += len(tr)
        assert cost == row["flops"]
        flop += sum(cost.values())
        assert flop == row["cumulative_stage_flops"]
        updates += row["updates"]
        if row["updates"]:
            assert math.isfinite(row["grad"]) and math.isfinite(row["loss"])
    assert visited == stream and done["stage_flops"] == flop
    if arm != "sft":
        assert len(trace) == rollouts and updates == done["updates"]
        if FIXED:
            assert fixed.next_batch(flop, rollouts // 4, x) == 0
            if windows is not None:
                windows.extend(training_windows(seed, n, arm, rows, trace))
    return {
        "seed": seed,
        "m": n,
        "arm": arm,
        "unique": len(set(visited)),
        "visits": len(visited),
        "batches": len(rows),
        "updates": updates,
        "rollouts": rollouts,
        "mixed": mixed,
        "stage_flops": flop,
        "passes": len(visited) / len(set(visited)),
        "target_flops": budget if FIXED else None,
        "error_percent": 100 * (flop / budget - 1) if FIXED else None,
        "rollout_flops": sum(r["flops"]["rollout"] for r in rows),
        "update_flops": sum(r["flops"]["student_update"] for r in rows),
        "delta_l2": delta,
        "first_256_rollouts": first,
        "adapter": done["adapter"],
    }


@lru_cache(maxsize=30000)
def verify(uid, text, pred):
    assert pred == benchmark.outcome(DS, text)
    if pred in ("True", "False", "Unknown"):
        p, q = benchmark.decode(text)
        assert audit.z3_verify((DS, uid, p, [q], [pred])) == (DS, 1)
        return 1
    return 0


def run():
    result = []
    windows = []
    summary = Counter()
    dev = exp.pilot.dev()
    for seed in exp.SEEDS:
        spec = exp.design(seed)
        bank = {r["id"]: r for r in exp.examples(spec, "verdict")}
        for n in exp.GOLD:
            pair = {}
            for ep in sorted(folder(seed, n).parent.glob("*/evaluation.json")):
                p = ep.parent
                r = check_run(seed, n, p, spec, bank, windows)
                assert read(ep) == {
                    "outputs": sha(p / "dev.jsonl"),
                    "dev": exp.digest(dev),
                    "adapter": r["adapter"],
                }
                predictions = lines(p / "dev.jsonl")
                assert exp.ids(predictions) == exp.ids(dev)
                r["verified_verdicts"] = sum(
                    verify(data["id"], data["text"], data["prediction"])
                    for data in predictions
                )
                result.append(r)
                pair[p.name] = r
                summary.update(
                    {k: r[k] for k in ("verified_verdicts", "rollouts", "updates")}
                )
                print(seed, n, p.name, r["mixed"], r["delta_l2"], flush=True)
            if "repeat" in pair:
                assert (
                    pair["repeat"]["first_256_rollouts"]
                    == pair["v1024"]["first_256_rollouts"]
                )
    assert len({r["adapter"] for r in result}) == len(result)
    export_csv(ROOT / "training.csv", result)
    if windows:
        export_csv(ROOT / "training_windows.csv", windows)
    print(len(result), "policies", summary)


if __name__ == "__main__":
    run()
