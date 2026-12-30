"""Score matched fresh generations, keeping all draws from a question together."""

import argparse
from collections import Counter, defaultdict
from functools import cache

import numpy as np
from transformers import AutoTokenizer

from supervision import benchmark, compute, naming
from supervision import clean_sweep as sweep
from supervision import frozen_grpo as f

from . import verify_clean as verify
from .binary import export_csv

ROOT = f.ROOT
BOOTSTRAPS = 20_000
RANDOM_SEED = 73195
SETS = benchmark.SETS


def training_groups():
    rows = sweep.lines(sweep.end(1) / "samples.jsonl")
    audit = sweep.read(sweep.end(1).parent / "audit.json")
    groups = {}
    for j, (k, hits) in enumerate(audit["visits"]):
        batch = rows[4 * j : 4 * j + 4]
        assert len(batch) == 4 and all(x["id"] == k for x in batch)
        assert sum(v["reward"] for v in batch) == hits
        assert k not in groups
        groups[k] = "all_fail" if hits == 0 else "all_pass" if hits == 4 else "mixed"
    assert Counter(groups.values()) == {"mixed": 77, "all_fail": 58, "all_pass": 54}
    return groups


def read_rows(partial=False, *, lr_tag=None):
    """Pair with the frozen one-epoch start. Keep original group membership fixed."""
    after = ROOT
    if lr_tag is not None:
        from supervision import lr_sample

        after = lr_sample.sample_dir(lr_tag)
        assert sweep.read(after / "sampling_design.json") == lr_sample.schedule(lr_tag)

    def sample_path(j, stage):
        p = f.path(j, stage)
        return p if stage == "before" else after / "samples" / p.name

    prompts, refs = f.inputs()
    plan = sweep.read(ROOT / "design.json")
    assert plan["weights"] == f.checkpoint_ids()
    assert plan["n"] == f.DRAWS and plan["temperature"] == f.train.TEMP
    assert plan["limit"] == f.train.LIMIT and plan["reward"] == f.binary_reward.VERSION
    assert plan["top_k"] == 0 and plan["top_p"] == 1.0
    tokenizer = AutoTokenizer.from_pretrained(f.train.STUDENT, padding_side="left")
    enc = {k: f.train.tokens(tokenizer, r) for k, r in prompts.items()}
    assert plan["batches"] == f.batches(prompts, enc)
    orig = training_groups()
    bank = verify.source("train") | verify.source("dev")
    assert {k: verify.fol(row) for k, row in bank.items()} == refs
    answer = {
        k: benchmark.outcome(prompts[k]["dataset"], ref) for k, ref in refs.items()
    }
    assert set(answer.values()) <= {"True", "False", "Unknown"}
    assert all(row.get("verdict", answer[k]) == answer[k] for k, row in bank.items())
    files = {}
    rows = []
    checked = 0

    @cache
    def score(k, text, reason):
        ds = prompts[k]["dataset"]
        prediction = benchmark.outcome(ds, text)
        reward = (
            verify.independent(ds, bank[k], naming.clean_text(ds, text))
            if reason != "invalid"
            else 0
        )
        return prediction, reward

    for j, job in enumerate(plan["batches"]):
        if partial and not sample_path(j, "after").exists():
            continue
        stages = []
        for stage in f.STAGES:
            path = sample_path(j, stage)
            files[path.name] = f.weights.sha(path)
            data = sweep.lines(path)
            f.check_batch(data, job, stage, refs)
            assert tokenizer.batch_decode(
                [x["tokens"] for x in data], skip_special_tokens=True
            ) == [x["text"] for x in data]
            stages.append(data)
        for a, b in zip(*stages, strict=True):
            k = a["id"]
            assert k == b["id"] and a["draw"] == b["draw"]
            split = prompts[k]["split"]
            row = {
                "split": split,
                "dataset": prompts[k]["dataset"],
                "id": k,
                "group": orig.get(k, "unvisited" if split == "train" else "dev"),
                "draw": a["draw"],
                "seed": a["seed"],
                "text_change": int(a["text"] != b["text"]),
                "token_change": int(a["tokens"] != b["tokens"]),
                "gold_verdict": answer[k],
            }
            for rec in (a, b):
                pred, reward = score(k, rec["text"], rec["reason"])
                assert reward == rec["reward"], (k, reward, rec)
                checked += int(rec["reason"] != "invalid")
                tag = rec["stage"]
                row.update(
                    {
                        tag + "_pass": reward,
                        tag + "_reason": rec["reason"],
                        tag + "_verdict": pred,
                        tag + "_correct": int(pred == answer[k]),
                        tag + "_length": len(rec["tokens"]),
                    }
                )
            rows.append(row)
    if not partial:
        assert files == sweep.read(after / "samples.json")
        assert Counter(r["id"] for r in rows) == dict.fromkeys(prompts, f.DRAWS)
        assert len(rows) == len({(r["id"], r["draw"]) for r in rows}) == 288 * f.DRAWS
    return rows, checked


def stratum_bootstrap(values, rng, repeats=BOOTSTRAPS):
    """Sum stratum totals across independent within-dataset question resamples."""
    totals = np.zeros(repeats)
    count = 0
    for ds in sorted(values):
        diffs = np.asarray(values[ds], dtype=np.float64)
        n = len(diffs)
        if n:
            totals += diffs[rng.integers(n, size=(repeats, n))].sum(axis=1)
            count += n
    return totals / count


def metrics(rows, metric, split, subset, rng):
    a = "before_" + metric
    b = "after_" + metric
    n = len(rows)
    per = defaultdict(list)
    for r in rows:
        per[r["dataset"], r["id"]].append(r[b] - r[a])
    diffs = defaultdict(list)
    for (ds, _), vs in sorted(per.items()):
        assert len(vs) == f.DRAWS
        diffs[ds].append(np.mean(vs))
    old = sum(x[a] for x in rows)
    new = sum(x[b] for x in rows)
    boot = 100 * stratum_bootstrap(diffs, rng)
    low, high = np.quantile(boot, [0.025, 0.975])
    diff = 100 * (new - old) / n
    result = {
        "metric": metric,
        "split": split,
        "subset": subset,
        "questions": len(per),
        "pairs": n,
        "before": old,
        "after": new,
        "before_percent": 100 * old / n,
        "after_percent": 100 * new / n,
        "delta_pp": diff,
        "low_pp": float(low),
        "high_pp": float(high),
        "draw_gains": sum(x[b] > x[a] for x in rows),
        "draw_losses": sum(x[b] < x[a] for x in rows),
        "question_gains": sum(sum(v) > 0 for v in per.values()),
        "question_losses": sum(sum(v) < 0 for v in per.values()),
        "changed_texts": sum(x["text_change"] for x in rows),
    }
    return result, boot


def analyze(rows):
    rng = np.random.default_rng(RANDOM_SEED)
    results = []
    gaps = {}
    for metric in ["pass", "correct"]:
        overall = {}
        for split in f.SPLITS:
            data = [r for r in rows if r["split"] == split]
            subsets = {"all": data}
            subsets.update({ds: [r for r in data if r["dataset"] == ds] for ds in SETS})
            if split == "train":
                for g in ("mixed", "all_fail", "all_pass", "unvisited"):
                    subsets[g] = [r for r in data if r["group"] == g]
            for key, part in subsets.items():
                if not part:
                    continue
                stats, boot = metrics(part, metric, split, key, rng)
                results.append(stats)
                if key == "all":
                    overall[split] = (stats["delta_pp"], boot)
        if len(overall) == 2:
            train, dev = overall["train"], overall["dev"]
            lo, hi = np.quantile(train[1] - dev[1], [0.025, 0.975])
            gaps[metric] = {
                "train_minus_dev_delta_pp": train[0] - dev[0],
                "low_pp": float(lo),
                "high_pp": float(hi),
            }
    return results, gaps


def report(partial=False):
    rows, n_checked = read_rows(partial)
    summaries, gaps = analyze(rows)
    for r in summaries:
        print(
            r["metric"],
            r["split"],
            r["subset"],
            r["before"],
            r["after"],
            r["pairs"],
            *(round(r[v], 3) for v in ("delta_pp", "low_pp", "high_pp")),
            r["draw_gains"],
            r["draw_losses"],
            r["changed_texts"],
        )
    if not partial:
        print("Independent checks", n_checked, "of", 2 * len(rows), gaps)
        export_csv(ROOT / "paired_draws.csv", rows)
        export_csv(ROOT / "scores.csv", summaries)
        compute.save(
            ROOT / "scores.json",
            {
                "summary": summaries,
                "gaps": gaps,
                "resamples": BOOTSTRAPS,
                "bootstrap_seed": RANDOM_SEED,
                "independent_checks": n_checked,
                "draws": 2 * len(rows),
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    report(parser.parse_args().partial)
