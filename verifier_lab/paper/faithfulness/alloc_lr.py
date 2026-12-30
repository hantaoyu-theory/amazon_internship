"""Audit the 1e-4 SFT allocation sweep, review new text and export paired results."""

import argparse
from pathlib import Path

import numpy as np

from supervision import alloc_lr as runs
from supervision import clean_sweep as sw
from supervision import compute, lr_sweep, naming, sweep_audit
from supervision import verify_clean_models as weights

from . import grpo_diagnosis, lr_study, sweep, sweep_view
from . import verify_clean as verify
from .binary import export_csv

ROOT = runs.ROOT
NOTES = Path(__file__).with_suffix(".tsv")
METRICS = ("correct", "faithful", "equivalent")
TARGET_CSV = sw.ROOT / "allocations_by_lr.csv"


def audit(e):
    runs.validate(e)
    folder = runs.model(e)
    assert (folder.parent / "evaluation.json").is_file()
    info = sweep_audit.audit(e, folder=folder, initial_lr=float(runs.RATE))
    raw = sw.lines(folder / "samples.jsonl")
    first = sw.lines(sw.end(e) / "samples.jsonl")[:96]
    assert len(first) == 96 and raw[:96] == first
    bank = verify.source("train")
    checked = 0
    for row in raw:
        if row["reason"] == "invalid":
            assert row["reward"] == 0
            continue
        k = row["id"]
        ds = k.split(":")[0]
        assert (
            verify.independent(ds, bank[k], naming.clean_text(ds, row["text"]))
            == row["reward"]
        ), (e, k)
        checked += 1
    info.update(
        independent=checked,
        initial_batch_matched=len(first),
        initial_lr=float(runs.RATE),
    )
    compute.save(ROOT / f"audit_{e}.json", info)
    print(
        e,
        info["groups"]["all"],
        info["updates"],
        "updates, deviation",
        round(100 * info["deviation"], 3),
        "%",
    )
    assert info["matched"]


def collect():
    bank, old, recent, _ = lr_study.collect()
    known = old | recent
    new = {}
    for r in verify.sheet(NOTES):
        key = r["id"], r["text_sha256"]
        assert (
            key[0] in bank and len(key[1]) == 64 and key not in known and key not in new
        )
        assert (
            r["reading"] in ("faithful", "error", "qualified")
            and r["reading_note"].strip()
        )
        assert (
            r["query_reading"] == "faithful"
            or r["reading"] == r["query_reading"] == "error"
        )
        new[key] = {x: r[x] for x in ("reading", "reading_note", "query_reading")}
    raw = {}
    for e in sw.EPOCHS:
        path = runs.directory(e)
        meta = path / "evaluation.json"
        if not meta.exists():
            continue
        d = sw.read(meta)
        assert d["generations"]["final"] == weights.sha(path / "final.jsonl")
        assert d["generations"]["prefix"] == weights.sha(sw.output(e, "prefix"))
        assert d["active"] and d["adapter"] == weights.sha(runs.model(e) / sw.ADAPTER)
        raw[e] = verify.index(sw.lines(path / "final.jsonl"), bank)
    return bank, known, new, raw


def queue():
    bank, known, new, raw = collect()
    fresh = {}
    for rows in raw.values():
        for k, r in rows.items():
            key = verify.identity(k, r["text"])
            if key not in known and key not in new:
                fresh[key] = {
                    "id": k,
                    "text_sha256": key[1],
                    "context": bank[k]["context"],
                    "statement": bank[k]["statement"],
                    "text": r["text"],
                }
    compute.save(ROOT / "pending.json", [fresh[k] for k in sorted(fresh)])
    print(len(raw), "GRPO policies,", len(new), "new readings,", len(fresh), "unread")


def results(final):
    bank, known, new, raw = collect()
    ratings = known | new
    original, _ = sweep.review_available(False)
    scores = {k: v for k, v in original.items() if not k.startswith("after")}
    audits = {}
    seen = set()
    for e, rows in raw.items():
        keys = {verify.identity(k, r["text"]) for k, r in rows.items()}
        path = ROOT / f"audit_{e}.json"
        if not keys <= ratings.keys() or not path.is_file():
            assert not final, e
            continue
        a = sw.read(path)
        assert a["matched"] and a["adapter_sha256"] == weights.sha(
            runs.model(e) / sw.ADAPTER
        )
        assert a["initial_lr"] == float(runs.RATE) and a["epoch"] == e
        audits[e] = a
        scores[f"after{e}"] = {
            k: verify.score(k, r, bank[k], ratings) for k, r in rows.items()
        }
        if e in runs.NEW:
            seen.update(keys)
    if final:
        assert (ROOT / "finished.json").is_file() and len(audits) == 6
        assert new.keys() <= seen and len(scores) == 13
    for r in verify.sheet(sw.ROOT / "checkpoints.csv"):
        assert all(
            int(r[k]) == v
            for k, v in sweep.counts(original[r["checkpoint"]], r["dataset"]).items()
        )
    for r in verify.sheet(lr_sweep.ROOT / "greedy.csv"):
        if r["policy"] == runs.RATE:
            assert all(
                int(r[k]) == v
                for k, v in sweep.counts(scores["after1"], r["dataset"]).items()
            )
    review = {
        "new_outputs": 96 * sum(e in audits for e in runs.NEW),
        "distinct": len(seen),
        "reused": len(seen & known.keys()),
        "new": len(seen & new.keys()),
    }
    return scores, original, audits, review


def budget_table(scores, original, audits):
    def cells(prefix, vals):
        return {prefix + "_" + m: vals[m] if vals else "" for m in METRICS}

    control = sw.read(sw.clean_run.SFT / "audit.json")
    assert control["adapter_sha256"] == weights.sha(sw.clean_run.SFT / sw.ADAPTER)
    table = []
    for i, r in enumerate(verify.sheet(sw.ROOT / "summary.csv"), 1):
        sft = r["checkpoint"] == "sft"
        assert sft == (i == 7)
        prior = "sft" if sft else f"before{i}"
        key = r["checkpoint"]
        b = sweep.counts(scores[prior], "all")
        ref = None if sft else sweep.counts(original[key], "all")
        a = audits.get(i)
        new = sweep.counts(scores[key], "all") if a else None
        split = 100 if sft else 100 * sw.cost(i) / sw.BUDGET
        total = control["flops"] if sft else a["total_flops"] if a else ""
        table.append(
            {
                "sft_epochs": r["sft_epochs"],
                "sft_target_pct": round(split, 1),
                "grpo_target_pct": round(100 - split, 1),
                "dev_questions": b["n"],
                **cells("sft", b),
                "grpo_1e-4_status": "SFT only"
                if sft
                else "measured"
                if a
                else "unmeasured",
                **cells("grpo_1e-4", new),
                **cells("grpo_5e-6", ref),
                "total_flops_1e-4_or_control": total,
                "sft_actual_pct": round(100 * a["share"], 3)
                if a
                else 100
                if sft
                else "",
                "grpo_updates": a["updates"] if a else 0 if sft else "",
                "grpo_visits": a["groups"]["all"]["visits"] if a else 0 if sft else "",
                "mixed_groups": a["groups"]["all"]["mixed"] if a else 0 if sft else "",
            }
        )
    assert len(table) == 7
    return table


def report(final):
    scores, original, audits, review = results(final)
    rows = budget_table(scores, original, audits)
    print(review)
    rng = np.random.default_rng(grpo_diagnosis.RANDOM_SEED)
    contrasts = []
    arms = []
    for e, a in audits.items():
        tag = f"after{e}"
        arm = {
            "tag": tag,
            "epoch": e,
            "share": a["share"],
            "groups": a["groups"],
            "initial_lr": runs.RATE,
        }
        arms.append(arm)
        for ref, start in [
            ("own_sft", scores[f"before{e}"]),
            ("sft_only", scores["sft"]),
            ("5e-6", original[tag]),
        ]:
            for m in METRICS:
                contrast = lr_study.greedy_contrast(start, scores[tag], m, rng)
                contrasts.append({"epoch": e, "reference": ref, **contrast})
        print(e, *[rows[e - 1]["grpo_1e-4_" + m] for m in METRICS])
    arms.append({"tag": "sft", "share": 1.0})
    for arm in arms:
        arm["scores"] = {
            ds: sweep.counts(scores[arm["tag"]], ds) for ds in sweep_view.SETS
        }
    export_csv(ROOT / "contrasts.csv", contrasts)
    export_csv(ROOT / "checkpoints.csv", sweep.table(scores))
    export_csv(
        ROOT / "translations.csv",
        [
            {"checkpoint": tag, **r}
            for tag, items in scores.items()
            for r in items.values()
        ],
    )
    compute.save(
        ROOT / "summary.json", {"allocations": rows, "review": review, "final": final}
    )
    sweep_view.reader(ROOT / "review.html", arms, scores)
    if final:
        sweep_view.figure(ROOT, arms, scores)
    tmp = ROOT / "allocations.tmp"
    export_csv(tmp, rows)
    tmp.replace(TARGET_CSV)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["audit", "queue", "status", "report"])
    p.add_argument("epoch", type=int, choices=sw.EPOCHS, nargs="?")
    args = p.parse_args()
    if args.action == "audit":
        if not args.epoch:
            p.error("missing epoch")
        audit(args.epoch)
    elif args.action == "queue":
        queue()
    else:
        report(args.action == "report")
