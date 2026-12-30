"""Compare training with verdicts alone and with both verdicts and FOL, using the same initial model and problems."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .coverage import BASE, prompts
from .train import evaluate, fit

METHODS = {
    "sft": "SFT",
    "sft_grpo": "SFT + RL",
    "sft_opd": "SFT + OPD",
    "grpo": "RL",
    "opd_verdict": "OPD",
}
# Resume an already running GRPO fit before training the two SFT continuations.
ORDER = ("sft", "grpo", "sft_grpo", "sft_opd", "opd_verdict")
AFTER_SFT = {"sft_grpo", "sft_opd"}
VERDICT_ONLY = {"grpo", "opd_verdict"}
FOL = {"sft"} | AFTER_SFT
VERDICT = VERDICT_ONLY | AFTER_SFT
MODES = {
    "sft": "warm",
    "sft_grpo": "grpo",
    "sft_opd": "opd_verdict",
    "grpo": "grpo",
    "opd_verdict": "opd_verdict",
}


def work(seed):
    return BASE / "schema" / f"s{seed}"


def path(seed, n, arm):
    return work(seed) / f"n{n}/{arm}"


def prepare(arm, n, seed):
    assert arm in ORDER
    mode = MODES[arm]
    data = prompts(n, seed, mode)
    ids = [r["id"] for r in data]
    assert len({r["world"] for r in data}) == len(ids) == 3 * n
    assert all(
        ("reference" in r) == (arm == "sft") and ("y" in r) == (arm in VERDICT)
        for r in data
    )
    parent = ""
    if arm in AFTER_SFT:
        parent = str(path(seed, n, "sft"))
    info = {
        "arm": arm,
        "input_format": "schema",
        "budget_per_dataset": n,
        "seed": seed,
        "ids": ids,
        "unique_questions": len(ids),
        "verdicts_used": len(ids) if arm in VERDICT else 0,
        "fol_used": len(ids) if arm in FOL else 0,
    }
    for r in data:
        r["layout"] = "schema"
    info["retained_by_dataset"] = dict(Counter(r["dataset"] for r in data))
    return mode, parent, data, info


def train(arm, n, seed):
    root = path(seed, n, arm)
    if (root / "recipe.json").exists():
        return
    mode, parent, data, meta = prepare(arm, n, seed)
    if parent:
        recipe = json.loads((Path(parent) / "recipe.json").read_text())
        assert (
            recipe["experiment"]["arm"] == "sft"
            and recipe["ids"] == meta["ids"]
            and not recipe["ad"]
        )
    if arm in VERDICT_ONLY:
        assert not parent and not meta["fol_used"]
    lr = {"warm": 0.00016, "grpo": 0.000005, "opd_verdict": 0.00002}[mode]
    fit(
        mode,
        n,
        seed,
        root,
        parent,
        lr,
        data=data,
        metadata=meta,
    )


def score(arm, n, seed):
    root = path(seed, n, arm)
    if (root / "dev.metrics.json").exists():
        return
    assert (root / "recipe.json").exists()
    evaluate(root, "dev", 32, layout="schema")


def resources(root):
    recipe = json.loads((root / "recipe.json").read_text())
    meta = recipe["experiment"]
    stages = [root]
    if recipe["ad"]:
        stages.insert(0, Path(recipe["ad"]))
    logs = [
        [json.loads(s) for s in (p / "train.jsonl").read_text().splitlines()]
        for p in stages
    ]

    def total(k):
        return sum(row.get(k, 0) for log in logs for row in log)

    return {
        "fol_used": meta["fol_used"],
        "verdicts_used": meta["verdicts_used"],
        "unique_questions": meta["unique_questions"],
        "retained": sum(meta["retained_by_dataset"].values()),
        "updates": total("updates"),
        "seconds": round(sum(log[-1]["seconds"] for log in logs), 2),
        "rollout_tokens": total("rollout_tokens"),
        "teacher_tokens": total("teacher_tokens"),
        "mixed_groups": total("variable_groups"),
    }


def report(seed, budgets):
    out = []
    shared_eval = None
    previous = []
    for n in budgets:
        expected = [r["id"] for r in prompts(n, seed, "prompt")]
        assert expected[: len(previous)] == previous
        previous = expected
        for arm, label in METHODS.items():
            root = path(seed, n, arm)
            if not (root / "dev.metrics.json").exists():
                continue
            recipe = json.loads((root / "recipe.json").read_text())
            meta = recipe["experiment"]
            assert recipe["ids"] == meta["ids"] == expected
            assert recipe["mode"] == MODES[arm] and meta["arm"] == arm
            assert recipe["ad"] == (
                str(path(seed, n, "sft")) if arm in AFTER_SFT else ""
            )
            assert meta["fol_used"] == (3 * n if arm in FOL else 0)
            assert meta["verdicts_used"] == (3 * n if arm in VERDICT else 0)
            eval_ids = [
                json.loads(s)["id"]
                for s in (root / "dev.jsonl").read_text().splitlines()
            ]
            if shared_eval is None:
                shared_eval = eval_ids
            assert shared_eval == eval_ids and len(set(eval_ids)) == 96
            out.append(
                dict(
                    arm=arm,
                    method=label,
                    n=n,
                    **resources(root),
                    dev=json.loads((root / "dev.metrics.json").read_text()),
                )
            )
    f = work(seed) / "summary.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.with_suffix(".tmp").write_text(json.dumps(out, indent=2))
    f.with_suffix(".tmp").replace(f)
    progress(seed, budgets, out)
    print(
        "Verified",
        [(r["n"], r["arm"], round(100 * r["dev"]["macro_accuracy"], 1)) for r in out],
        flush=True,
    )


def progress(seed, budgets, out):
    lines = [
        "# Fixed-pass pilot with unequal training costs",
        "",
        f"Use these runs for calibration only. The SFT row is the shared starting checkpoint. The compute-matched SFT baseline continues training from it. See the [matched comparison](../../../flops/s{seed}/comparison.md).",
        "",
        f"Development only, seed {seed}. Each budget is the number of distinct training problems per dataset. The same 96 development questions are used for all methods, 32 per dataset. Scores are percentages. A dash means the evaluation is pending.",
        "",
        "| Total problems | Per dataset | Method | ProverQA | ProofWriter | ProntoQA | Mean accuracy | Formula match | Train seconds |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    index = {(r["n"], r["arm"]): r for r in out}
    for n in budgets:
        for arm, label in METHODS.items():
            row = index.get((n, arm))
            cells = ["—"] * 6
            if row:
                d = row["dev"]
                scores = [
                    d[key]["accuracy"]
                    for key in ("proverqa", "proofwriter", "prontoqa")
                ] + [d["macro_accuracy"], d["macro_structure"]]
                cells = [f"{v * 100:.1f}" for v in scores] + [f"{row['seconds']:.1f}"]
            lines.append(f"| {3 * n} | {n} | {label} | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "RL uses GRPO with solver verdict rewards. OPD gives the frozen teacher the verdict. Both second stages reuse the same questions as SFT. Training time includes the initial SFT cost for both continuations and excludes evaluation. Formula match checks ordered formula trees up to consistent renaming.",
            "",
        ]
    )
    lines.extend(
        [
            "## RL training signal",
            "",
            "An informative problem has at least one success and one failure among the four sampled translations. Only these problems contribute a nonzero group-relative advantage.",
            "",
            "| Total problems | Method | Informative problems | Share |",
            "|---:|---|---:|---:|",
        ]
    )
    for row in out:
        if row["arm"] in ("grpo", "sft_grpo"):
            k = row["mixed_groups"]
            total = row["unique_questions"]
            lines.append(
                f"| {total} | {row['method']} | {k} | {100 * k / total:.1f}% |"
            )
    lines.append("")
    f = work(seed) / "comparison.md"
    f.with_suffix(".tmp").write_text("\n".join(lines))
    f.with_suffix(".tmp").replace(f)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("operation", choices=("train", "score", "report"))
    a.add_argument("arm", choices=ORDER)
    a.add_argument("n", type=int)
    a.add_argument("--seed", type=int, default=73)
    args = a.parse_args()
    if args.operation == "report":
        report(args.seed, sorted({16, 64, args.n} - {0}))
    elif args.operation == "train":
        train(args.arm, args.n, args.seed)
    else:
        score(args.arm, args.n, args.seed)
