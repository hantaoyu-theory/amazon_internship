"""Aggregate fixed-checkpoint likelihoods and the replay of the saved GRPO batches."""

import argparse
from collections import defaultdict
from statistics import mean

from supervision import clean_sweep as sweep
from supervision import compute
from supervision import frozen_grpo as f

from .binary import export_csv
from .grpo_diagnosis import ROOT, SETS, training_groups


def losses(rows):
    return {
        "questions": len(rows),
        "tokens": sum(v["tokens"] for v in rows),
        "nll": -sum(r["logp"] for r in rows) / sum(r["tokens"] for r in rows),
        "question_avg": -mean(v["logp"] / v["tokens"] for v in rows),
    }


def gold_report():
    ids = f.checkpoint_ids()
    params = sweep.read(ROOT / "parameters.json")
    groups = training_groups()
    stages = (
        [("before", ids["prefix"])]
        + [(f"batch{i}", r["sha"]) for i, r in enumerate(params["steps"], 1)]
        + [("sft2", params["second_epoch_sha"])]
    )
    assert stages[-2][1] == ids["adapter"]
    prompts, _ = f.inputs()
    answers = []
    scores = []
    lengths = None
    for i, (key, digest) in enumerate(stages):
        obj = sweep.read(ROOT / "teacher" / (key + ".json"))
        assert obj["sha"] == digest
        rows = obj["gold"]
        sizes = {r["id"]: r["tokens"] for r in rows}
        assert (
            len(rows) == len(sizes) == len(prompts) and sizes.keys() == prompts.keys()
        )
        assert lengths is None or sizes == lengths
        lengths = sizes
        answers.extend({"stage": key, **r} for r in rows)
        for split in ("train", "dev"):
            subset = [r for r in rows if r["split"] == split]
            assert len(subset) == (192 if split == "train" else 96)
            slices = {"all": subset}
            for ds in SETS:
                slices[ds] = [r for r in subset if prompts[r["id"]]["dataset"] == ds]
            if split == "train":
                for g in ("mixed", "all_pass", "all_fail"):
                    slices[g] = [r for r in subset if groups.get(r["id"]) == g]
            for ds, data in slices.items():
                stats = losses(data)
                scores.append(
                    {
                        "stage": key,
                        "grpo_steps": i * 2 if key != "sft2" else 0,
                        "split": split,
                        "subset": ds,
                        **stats,
                    }
                )
                if ds in ("all", "mixed"):
                    print(key, split, ds, round(stats["nll"], 7))
    export_csv(ROOT / "gold_per_question.csv", answers)
    export_csv(ROOT / "gold_loss.csv", scores)
    compute.save(ROOT / "gold_loss.json", scores)
    return scores


def compare_group(group, mode):
    assert len(group) == 4 and {x["passed"] for x in group} == {0, 1}
    out = {"pass_count": sum(x["passed"] for x in group)}
    for k in ("per_token_delta", "logp_delta"):
        p, m = [
            mean(x[mode + "_" + k] for x in group if x["passed"] == v) for v in (1, 0)
        ]
        out[k + "_pass"] = p
        out[k + "_fail"] = m
        out[k + "_margin"] = p - m
    out["clipped_gain"] = mean(x[mode + "_clipped_gain"] for x in group)
    return out


def replay_report():
    p = sweep.read(ROOT / "replay" / "measured.json")
    assert p["weights"] == f.checkpoint_ids() and p["reproduced"] == 756
    rows = p["rows"]
    assert len(rows) == len({(r["id"], r["draw"]) for r in rows}) == 308
    raw = sweep.lines(sweep.end(1) / "samples.jsonl")
    for j in range(1, 9):
        tok = sweep.read(ROOT / "replay" / f"batch{j}.json")
        original = [r for r in raw if r["step"] == j - 1]
        assert tok["ids"] == [r["id"] for r in original]
        assert list(map(len, tok["responses"])) == [
            r["response_tokens"] for r in original
        ]
    groups = defaultdict(list)
    for r in rows:
        groups[r["id"]].append(r)
    assert set(groups) == {k for k, v in training_groups().items() if v == "mixed"}
    samples = []
    for k, g in groups.items():
        for mode in ["batch", "full"]:
            samples.append(
                {
                    "mode": mode,
                    "id": k,
                    "batch": g[0]["batch"],
                    **compare_group(g, mode),
                }
            )
    export_csv(ROOT / "training_preferences.csv", samples)
    aggregates = []
    for j in [*range(1, 9), 0]:
        for mode in ("batch", "full"):
            part = [
                x for x in samples if (not j or x["batch"] == j) and x["mode"] == mode
            ]
            traces = [r for r in rows if not j or r["batch"] == j]
            all_draws = sum(1 for x in raw if not j or x["step"] + 1 == j)
            assert len(part) * 4 == len(traces)
            vals = {
                "mode": mode,
                "batch": j if j else "all",
                "groups": len(part),
                "positive_margins": sum(x["per_token_delta_margin"] > 0 for x in part),
                "positive_surrogate": sum(x["clipped_gain"] > 0 for x in part),
                "pass_shift": mean(x["per_token_delta_pass"] for x in part),
                "fail_shift": mean(x["per_token_delta_fail"] for x in part),
                "margin_shift": mean(x["per_token_delta_margin"] for x in part),
                "mean_sequence_margin": mean(x["logp_delta_margin"] for x in part),
                "clipped_gain": sum(x[mode + "_clipped_gain"] for x in traces)
                / all_draws,
                "tokens": sum(x["tokens"] for x in traces),
                "outside_clip": sum(x[mode + "_outside_clip"] for x in traces),
            }
            aggregates.append(vals)
            if mode == "batch" or not j:
                print(
                    j,
                    mode,
                    vals["positive_margins"],
                    "/",
                    len(part),
                    "preference",
                    round(vals["margin_shift"], 7),
                    "objective",
                    round(vals["clipped_gain"], 7),
                )
    compute.save(ROOT / "optimizer.json", aggregates)
    export_csv(ROOT / "optimizer.csv", aggregates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["gold", "replay"])
    {"gold": gold_report, "replay": replay_report}[parser.parse_args().action]()
