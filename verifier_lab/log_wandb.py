"""Optionally export fixed-budget metrics after scoring. The default prints a preview."""

import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path("runs/substitution_fixed")
MODEL = "Qwen/Qwen3-1.7B"


def csv_rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def key(r):
    return f"s{r['seed']}.n{r['m']}.{('v' + r['x']) if int(r['x']) else 'sft'}"


def export_data(summary, checkpoints):
    name = key(summary)
    path = ROOT.joinpath(*name.split("."))
    recipe = json.loads((path / "recipe.json").read_bytes())
    config = {
        "model": MODEL,
        "revision": json.loads(Path("revisions.json").read_bytes())[MODEL],
        "data": "proverqa_release_v1",
        "seed": int(summary["seed"]),
        "gold_fol": int(summary["m"]),
        "verdicts": int(summary["x"]),
        "stage": "grpo" if int(summary["x"]) else "sft",
    }
    for field in [
        "lr",
        "target_flops",
        "group",
        "temperature",
        "limit",
        "epochs",
        "steps",
    ]:
        if field in recipe:
            config[field] = recipe[field]
    metrics = {
        "dev/questions": int(summary["total"]),
        "dev/pending": int(summary["pending"]),
    }
    for col, label in [
        ("correct", "accuracy"),
        ("faithful", "faithfulness"),
        ("both", "both"),
    ]:
        if summary[col]:
            metrics["dev/" + label] = int(summary[col]) / int(summary["total"])
    for col in ["sft_flops", "grpo_flops", "sft_steps", "grpo_updates", "sft_visits"]:
        metrics["compute/" + col] = int(summary[col])
    metrics["compute/grpo_visits"] = int(summary["visits"])
    by_batch = {int(r["batches"]): r for r in checkpoints if key(r) == name}
    training = []
    if 0 in by_batch:
        training.append(
            {
                "stage_pct": 0.0,
                "dev/verdict_accuracy": float(by_batch[0]["accuracy_pct"]) / 100,
            }
        )
    with (path / "train.jsonl").open() as f:
        for i, line in enumerate(f, 1):
            row = json.loads(line)
            record = {
                "train/" + col: row[col]
                for col in (
                    "loss",
                    "grad",
                    "lr",
                    "tokens",
                    "input_tokens",
                    "updates",
                    "variable_groups",
                    "cumulative_stage_flops",
                )
                if isinstance(row.get(col), (int, float)) and math.isfinite(row[col])
            }
            if row["rollout_tokens"]:
                record["train/reward"] = row["successes"] / row["prompts"]
            spent = row["cumulative_stage_flops"]
            record["stage_pct"] = (
                100
                * spent
                / (metrics["compute/grpo_flops"] or metrics["compute/sft_flops"])
            )
            if i in by_batch:
                point = by_batch[i]
                if int(point["stage_flops"]) != spent:
                    raise ValueError(f"Checkpoint mismatch at {name} batch {i}")
                record["dev/verdict_accuracy"] = float(point["accuracy_pct"]) / 100
            training.append(record)
    if (
        len(training) != recipe["steps"] + int(0 in by_batch)
        or training[-1].get("dev/verdict_accuracy") is None
    ):
        raise ValueError(f"Missing endpoint for {name}")
    if not math.isclose(training[-1]["dev/verdict_accuracy"], metrics["dev/accuracy"]):
        raise ValueError(f"Endpoint mismatch for {name}")
    return config, metrics, training


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode", choices=["preview", "offline", "online"], default="preview"
    )
    p.add_argument("--entity")
    p.add_argument("--project")
    p.add_argument("--group")
    p.add_argument("--only", nargs="+", help="One or more names, e.g. s73.n64.v1024")
    args = p.parse_args()
    if args.mode != "preview" and not (args.entity and args.project and args.group):
        p.error("Specify --entity, --project and --group for W&B.")
    scores = {key(r): r for r in csv_rows("summary.csv")}
    checkpoints = csv_rows("accuracy_points.csv")
    selected = list(dict.fromkeys(args.only or scores))
    if not selected or not set(selected) <= scores.keys():
        p.error("Select completed runs from the summary table.")
    items = [(name, *export_data(scores[name], checkpoints)) for name in selected]
    for name, config, metrics, history in items:
        print(name, json.dumps(metrics, sort_keys=True))
        if args.mode == "preview":
            continue
        import wandb

        with wandb.init(
            mode=args.mode,
            entity=args.entity,
            project=args.project,
            group=args.group,
            name=name,
            job_type=config["stage"],
            config=config,
            save_code=False,
            settings=wandb.Settings(
                disable_git=True,
                console="off",
                x_disable_meta=True,
                x_disable_machine_info=True,
                x_disable_stats=True,
                disable_job_creation=True,
            ),
        ) as run:
            run.define_metric("stage_pct")
            run.define_metric("train/*", step_metric="stage_pct")
            run.define_metric("dev/verdict_accuracy", step_metric="stage_pct")
            for row in history:
                run.log(row)
            run.summary.update(metrics)


if __name__ == "__main__":
    main()
