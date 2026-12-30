"""Verify the LR comparison, prepare blinded review, and export paired scores."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from supervision import clean_sweep as sw
from supervision import compute, naming, sweep_audit
from supervision import frozen_grpo as f
from supervision import frozen_measures as fm
from supervision import lr_sweep as lr
from supervision import verify_clean_models as weights

from . import grpo_diagnosis as diag
from . import grpo_movement as move
from . import sweep, sweep_view
from . import verify_clean as verify
from .binary import export_csv

ROOT = lr.ROOT
NOTES = Path(__file__).with_suffix(".tsv")
SETS = sweep.SETS
REF = {"sft1": "before1", "sft2": "before2", "sft_only": "sft", lr.BASE: "after1"}


def audit(tag):
    lr.validate(tag)
    result = sweep_audit.audit(1, folder=lr.model(tag), initial_lr=float(tag))
    assert result["matched"]
    first = sw.lines(lr.model(lr.BASE) / "samples.jsonl")[:96]
    train = sw.lines(lr.model(tag) / "samples.jsonl")
    assert first == train[:96] and len(first) == 96
    bank = verify.source("train")
    checked = 0
    for r in train:
        if r["reason"] == "invalid":
            assert not r["reward"]
            continue
        k = r["id"]
        ds = k.split(":")[0]
        assert (
            verify.independent(ds, bank[k], naming.clean_text(ds, r["text"]))
            == r["reward"]
        ), (tag, k)
        checked += 1
    result.update(
        {
            "lr": tag,
            "independent": checked,
            "initial_batch_matched": len(first),
            "weight_norm": fm.weight_norm(fm.factors(lr.model(tag))),
        }
    )
    compute.save(ROOT / f"audit_{tag}.json", result)
    print(
        tag,
        result["updates"],
        "updates",
        result["groups"]["all"],
        "deviation",
        result["deviation"],
        "norm",
        result["weight_norm"],
    )


def collect():
    bank = verify.source("dev")
    old, prev = sweep.labels(bank)
    known = old | prev
    new = {}
    for row in verify.sheet(NOTES):
        key = row["id"], row["text_sha256"]
        assert (
            key[0] in bank and len(key[1]) == 64 and key not in known and key not in new
        )
        assert row["reading"] in ("error", "qualified", "faithful")
        assert (
            row["query_reading"] == "faithful"
            or row["reading"] == row["query_reading"] == "error"
        )
        assert row["reading_note"].strip()
        new[key] = {v: row[v] for v in ("reading", "query_reading", "reading_note")}
    raw = {}
    for tag in lr.NEW:
        meta = lr.directory(tag) / "evaluation.json"
        if meta.exists():
            path = lr.directory(tag) / "final.jsonl"
            assert weights.sha(path) == sw.read(meta)["generations"]["final"]
            raw[tag] = verify.index(sw.lines(path), bank)
    return bank, known, new, raw


def queue():
    bank, known, new, raw = collect()
    fresh = {}
    for items in raw.values():
        for k, r in items.items():
            key = verify.identity(k, r["text"])
            if key in known or key in new:
                continue
            fresh[key] = {
                "id": k,
                "text_sha256": key[1],
                "context": bank[k]["context"],
                "statement": bank[k]["statement"],
                "text": r["text"],
            }
    compute.save(ROOT / "pending.json", [fresh[k] for k in sorted(fresh)])
    print(
        len(raw),
        "new policies",
        len(new),
        "new ratings",
        len(fresh),
        "unread",
        Counter(k[0].split(":")[0] for k in fresh),
    )


def losses(tag):
    if tag in REF:
        src = (
            f.ROOT
            / "teacher"
            / ({"sft1": "before", "sft2": "sft2", lr.BASE: "batch8"}[tag] + ".json")
        )
    else:
        src = lr.directory(tag) / "gold.json"
        assert (
            weights.sha(src) == sw.read(lr.directory(tag) / "evaluation.json")["gold"]
        )
        assert sw.read(src)["sha"] == weights.sha(lr.model(tag) / sw.ADAPTER)
    data = sw.read(src)["gold"]
    reference = sw.read(f.ROOT / "teacher/before.json")["gold"]
    assert [(r["id"], r["tokens"], r["split"]) for r in reference] == [
        (r["id"], r["tokens"], r["split"]) for r in data
    ]
    return {
        split: move.losses([r for r in data if r["split"] == split])["nll"]
        for split in ("train", "dev")
    }


def greedy_contrast(before, after, metric, rng):
    assert before.keys() == after.keys()
    by_dataset = {ds: [] for ds in SETS}
    for k in sorted(before):
        a, b = before[k], after[k]
        assert a["dataset"] == b["dataset"] and a["id"] == b["id"] == k
        by_dataset[a["dataset"]].append(int(b[metric]) - int(a[metric]))
    changes = [v for group in by_dataset.values() for v in group]
    boot = 100 * diag.stratum_bootstrap(by_dataset, rng)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "metric": metric,
        "n": len(changes),
        "gains": changes.count(1),
        "losses": changes.count(-1),
        "delta_pp": 100 * np.mean(changes),
        "low_pp": lo,
        "high_pp": hi,
    }


def changes(scores):
    """Which repairs are visible to a verdict-only evaluation?"""
    before = scores["sft1"]
    for tag, after in scores.items():
        if tag == "sft1":
            continue
        for k, a in before.items():
            b = after[k]
            yield {
                "policy": tag,
                "id": k,
                "dataset": a["dataset"],
                "gold_verdict": a["verdict"],
                "before": a["prediction"],
                "after": b["prediction"],
                "before_reading": a["reading"],
                "after_reading": b["reading"],
                "same_text": a["text"] == b["text"],
                **{
                    m + "_delta": int(b[m]) - int(a[m])
                    for m in ("correct", "faithful", "equivalent")
                },
            }


def reader(scores):
    # Use the existing offline reader to compare free text and review notes.
    arms = []
    for tag in lr.RATES:
        if tag in scores:
            info = sw.read(ROOT / f"audit_{tag}.json")
            arms.append(
                {
                    "tag": tag,
                    "rate": tag,
                    "share": info["share"],
                    "groups": info["groups"],
                }
            )
    arms.append({"tag": "sft", "share": 1.0})
    view = {("sft" if k == "sft_only" else k): v for k, v in scores.items()}
    for a in arms:
        a["scores"] = {ds: sweep.counts(view[a["tag"]], ds) for ds in ("all", *SETS)}
    sweep_view.reader(ROOT / "review.html", arms, view)


def greedy(final):
    bank, known, new, raw = collect()
    if final:
        assert len(raw) == 3
    ratings = known | new
    sources = sweep.paths()
    scores = {}
    refs = {tag: verify.index(sw.lines(sources[k]), bank) for tag, k in REF.items()}
    seen = set()
    for tag, items in (refs | raw).items():
        keys = {verify.identity(k, r["text"]) for k, r in items.items()}
        if not final and not keys <= ratings.keys():
            continue
        if tag in lr.NEW:
            seen.update(keys)
        scores[tag] = {
            k: verify.score(k, r, bank[k], ratings) for k, r in items.items()
        }
    if final:
        assert set(new) <= seen
    rng = np.random.default_rng(diag.RANDOM_SEED)
    export_csv(
        ROOT / "greedy_contrasts.csv",
        [
            {
                "reference": ref,
                "rate": tag,
                **greedy_contrast(scores[ref], scores[tag], metric, rng),
            }
            for tag in lr.RATES
            if tag in scores
            for ref in ("sft1", "sft2", "sft_only", *lr.RATES[: lr.RATES.index(tag)])
            if ref in scores
            for metric in ("correct", "faithful", "equivalent")
        ],
    )
    saved = verify.sheet(sw.ROOT / "checkpoints.csv")
    rows = []
    deltas = {}
    for tag, s in scores.items():
        for ds in ("all", *SETS):
            vals = sweep.counts(s, ds)
            rows.append({"policy": tag, "dataset": ds, **vals})
            if tag in REF:
                (before,) = [
                    r
                    for r in saved
                    if r["dataset"] == ds and r["checkpoint"] == REF[tag]
                ]
                assert all(int(before[k]) == v for k, v in vals.items())
        if tag in lr.RATES:
            deltas[tag] = {
                k: verify.diff(scores[k], s)
                for k in ("sft1", lr.BASE, "sft2", "sft_only")
            }
    table = []
    for tag in ("sft1", *lr.RATES, "sft2", "sft_only"):
        if tag not in scores:
            continue
        stats = sweep.counts(scores[tag], "all")
        flop = {
            "sft1": sw.cost(1),
            "sft2": sw.cost(2),
            "sft_only": sw.read(sw.clean_run.SFT / "audit.json")["flops"],
        }.get(tag)
        updates = visits = mixed = 0
        norm = ""
        if tag in lr.RATES:
            info = sw.read(ROOT / f"audit_{tag}.json")
            assert info["adapter_sha256"] == weights.sha(lr.model(tag) / sw.ADAPTER)
            flop = info["total_flops"]
            visits = info["groups"]["all"]["visits"]
            mixed = info["groups"]["all"]["mixed"]
            updates = info["updates"]
            norm = info["weight_norm"]
        loss = losses(tag) if tag != "sft_only" else {"train": "", "dev": ""}
        row = {
            "policy": tag,
            "estimated_flops": flop,
            "updates_grpo": updates,
            "visits_grpo": visits,
            "mixed_groups": mixed,
            "adapter_norm": norm,
            "nll_train": loss["train"],
            "nll_dev": loss["dev"],
            **stats,
        }
        print(
            tag,
            *(
                row[k]
                for k in (
                    "correct",
                    "faithful",
                    "equivalent",
                    "valid",
                    "nll_train",
                    "nll_dev",
                )
            ),
        )
        table.append(row)
    review = {
        "new_greedy_outputs": sum(tag in scores for tag in raw) * 96,
        "unique_new_policy_pairs": len(seen),
        "rated_previously": len(seen & known.keys()),
        "new_ratings": len(seen & new.keys()),
    }
    print(review)
    reader(scores)
    export_csv(ROOT / "changes.csv", list(changes(scores)))
    export_csv(ROOT / "summary.csv", table)
    export_csv(ROOT / "greedy.csv", rows)
    export_csv(
        ROOT / "translations.csv",
        [{"policy": k, **v} for k, s in scores.items() for v in s.values()],
    )
    compute.save(
        ROOT / "greedy.json",
        {"policies": list(scores), "review": review, "changes": deltas},
    )


def sample(tag):
    rows, checks = diag.read_rows(lr_tag=None if tag == lr.BASE else tag)
    metrics, gaps = diag.analyze(rows)
    if tag == lr.BASE:
        prior = sw.read(f.ROOT / "scores.json")
        assert prior["summary"] == metrics and prior["gaps"] == gaps
    export_csv(ROOT / f"paired_{tag}.csv", rows)
    compute.save(
        ROOT / f"sampled_{tag}.json",
        {"summary": metrics, "gaps": gaps, "independent": checks},
    )
    print(tag, checks, "cross-checked")
    for m in metrics:
        if m["subset"] == "all":
            print(
                m["metric"],
                m["split"],
                m["before"],
                m["after"],
                m["pairs"],
                m["delta_pp"],
            )


def matched_pair(a, b):
    """Compare two endpoints, ensuring their shared SFT draw and prompt match."""
    assert a.keys() == b.keys()
    for key in a:
        if key.startswith("before_") or key in (
            "id",
            "dataset",
            "draw",
            "seed",
            "split",
            "gold_verdict",
            "group",
        ):
            assert a[key] == b[key], (key, a.get("id"))
    return {
        "id": a["id"],
        "dataset": a["dataset"],
        "split": a["split"],
        "text_change": 0,  # Full text is not in the paired CSV. Drop this field below.
        **{
            f"{s}_{metric}": int(r["after_" + metric])
            for s, r in [("before", a), ("after", b)]
            for metric in ("pass", "correct")
        },
    }


def compare():
    all_scores = []
    results = []
    tables = {}
    rng = np.random.default_rng(diag.RANDOM_SEED)
    for tag in lr.RATES:
        meta = sw.read(ROOT / f"sampled_{tag}.json")
        all_scores.extend({"rate": tag, **s} for s in meta["summary"])
        data = verify.sheet(ROOT / f"paired_{tag}.csv")
        tables[tag] = data
        assert len(data) == 2304
        for ref in lr.RATES[: lr.RATES.index(tag)]:
            pairs = [matched_pair(a, b) for a, b in zip(tables[ref], data, strict=True)]
            for metric in ("pass", "correct"):
                for split in f.SPLITS:
                    part = [r for r in pairs if r["split"] == split]
                    stats, _ = diag.metrics(part, metric, split, "all", rng)
                    del stats["changed_texts"]
                    results.append({"reference": ref, "rate": tag, **stats})
    export_csv(ROOT / "sampled.csv", all_scores)
    export_csv(ROOT / "contrasts.csv", results)
    print("Verified matched draws", len(tables), len(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("queue", "audit", "status", "greedy", "sample", "compare")
    )
    parser.add_argument("tag", nargs="?", choices=lr.RATES)
    args = parser.parse_args()
    if args.action in ("audit", "sample"):
        if not args.tag:
            parser.error("missing rate")
        {"audit": audit, "sample": sample}[args.action](args.tag)
    elif args.action in ("status", "greedy"):
        greedy(args.action == "greedy")
    else:
        {"queue": queue, "compare": compare}[args.action]()
