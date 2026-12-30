"""Compare solver verdict rewards and ordered FOL rewards at fixed SFT checkpoints."""

import argparse
from pathlib import Path

import numpy as np

from supervision import clean_sweep as sw
from supervision import compute
from supervision import verdict_alloc as run
from supervision import verify_clean_models as weights

from . import alloc_lr as gold
from . import grpo_diagnosis, lr_study, sweep, sweep_view, verdict_audit
from . import verify_clean as verify
from .binary import export_csv

ROOT = run.ROOT
NOTES = Path(__file__).with_suffix(".tsv")
METRICS = gold.METRICS


def collect():
    bank, old, latest, _ = gold.collect()
    prior = old | latest
    new = {}
    for row in verify.sheet(NOTES):
        key = row["id"], row["text_sha256"]
        assert (
            key[0] in bank and len(key[1]) == 64 and key not in prior and key not in new
        )
        assert (
            row["reading"] in ("faithful", "qualified", "error")
            and row["reading_note"].strip()
        )
        assert (
            row["query_reading"] == "faithful"
            or row["query_reading"] == row["reading"] == "error"
        )
        new[key] = {k: row[k] for k in ("reading", "reading_note", "query_reading")}
    raw = {}
    for e in run.EPOCHS:
        d = run.directory(e)
        if not (d / "evaluation.json").is_file():
            continue
        meta = sw.read(d / "evaluation.json")
        path = d / "final.jsonl"
        assert meta["active"] and meta["adapter"] == weights.sha(
            run.model(e) / sw.ADAPTER
        )
        assert meta["generations"]["final"] == weights.sha(path)
        assert meta["generations"]["prefix"] == weights.sha(sw.output(e, "prefix"))
        raw[e] = verify.index(sw.lines(path), bank)
    return bank, prior, new, raw


def queue():
    bank, old, new, raw = collect()
    fresh = {}
    for rows in raw.values():
        for k, r in rows.items():
            key = verify.identity(k, r["text"])
            if key not in old and key not in new:
                fresh[key] = {
                    "id": k,
                    "text_sha256": key[1],
                    "text": r["text"],
                    "context": bank[k]["context"],
                    "statement": bank[k]["statement"],
                }
    compute.save(ROOT / "pending.json", [fresh[k] for k in sorted(fresh)])
    print(
        len(raw), "verdict policies,", len(new), "new readings,", len(fresh), "unread"
    )


def scores(final):
    bank, prior, new, raw = collect()
    labels = prior | new
    reference, _, _, _ = gold.results(True)
    out = {tag.replace("after", "gold"): rows for tag, rows in reference.items()}
    audits = {}
    seen = set()
    for e, items in raw.items():
        identities = {verify.identity(k, r["text"]) for k, r in items.items()}
        path = ROOT / f"audit_{e}.json"
        if not path.is_file() or not identities <= labels.keys():
            assert not final, e
            continue
        a = sw.read(path)
        assert e == a["epoch"] and a["adapter_sha256"] == weights.sha(
            run.model(e) / sw.ADAPTER
        )
        assert a["matched"] and a["initial_lr"] == float(run.RATE)
        audits[e] = a
        out[f"after{e}"] = {
            k: verify.score(k, r, bank[k], labels) for k, r in items.items()
        }
        seen.update(identities)
    if final:
        assert (
            (ROOT / "finished.json").is_file()
            and len(out) == 19
            and len(audits) == 6
            and new.keys() <= seen
        )
    info = {
        "outputs": 96 * len(audits),
        "distinct": len(seen),
        "reused": len(seen & prior.keys()),
        "new": len(seen & new.keys()),
    }
    return out, audits, info


def transitions(a, b):
    assert a.keys() == b.keys()
    same = [k for k in a if a[k]["correct"] and b[k]["correct"]]
    gains = sum(not a[k]["faithful"] and b[k]["faithful"] for k in same)
    losses = sum(a[k]["faithful"] and not b[k]["faithful"] for k in same)
    return {
        "same_correct": len(same),
        "same_correct_faithful_gains": gains,
        "same_correct_faithful_losses": losses,
        "text_changes": sum(a[k]["text"] != b[k]["text"] for k in a),
    }


def signal(verdict, fol):
    """Which reward varies within the four rollouts for a single question?"""
    assert len(verdict) == len(fol) == 4 and set(verdict + fol) <= {0, 1}
    v = len(set(verdict)) == 2
    f = len(set(fol)) == 2
    return "both" if v and f else "verdict" if v else "fol" if f else "neither"


def first_groups(e):
    rows = verify.sheet(ROOT / f"rollouts_e{e}.csv")
    first = [x for x in rows if x["batch"] == "1"]
    assert len(first) == 96 and len({x["id"] for x in first}) == 24
    for i in range(0, len(first), 4):
        group = first[i : i + 4]
        assert [int(x["draw"]) for x in group] == list(range(4))
        assert all(x["id"] == group[0]["id"] for x in group)
        v = [int(x["verdict_reward"]) for x in group]
        f = [int(x["gold_fol_reward"]) for x in group]
        yield {
            "epoch": e,
            "visit": i // 4 + 1,
            "id": group[0]["id"],
            "verdict_passes": sum(v),
            "fol_passes": sum(f),
            "disagreements": sum(a != b for a, b in zip(v, f, strict=True)),
            "mixed_under": signal(v, f),
        }


def cells(label, vals):
    return {
        label + "_" + key: vals[key] if vals else ""
        for key in (*METRICS, "qualified", "errors_with_correct_verdict", "valid")
    }


def budget_table(results, audits):
    old = sw.read(gold.ROOT / "summary.json")["allocations"]
    rows = []
    for e, row in enumerate(old, 1):
        control = e == 7
        before = sweep.counts(results["sft" if control else f"before{e}"], "all")
        fol = None if control else sweep.counts(results[f"gold{e}"], "all")
        a = audits.get(e)
        verdict = sweep.counts(results[f"after{e}"], "all") if a else None
        assert all(before[m] == row["sft_" + m] for m in METRICS)
        assert control or all(fol[m] == row["grpo_1e-4_" + m] for m in METRICS)
        rows.append(
            {
                **{
                    k: row[k]
                    for k in (
                        "sft_epochs",
                        "sft_target_pct",
                        "grpo_target_pct",
                        "dev_questions",
                    )
                },
                "status": "SFT only"
                if control
                else "measured"
                if verdict
                else "pending",
                **cells("sft", before),
                **cells("fol", fol),
                **cells("verdict", verdict),
                "fol_or_control_flops": row["total_flops_1e-4_or_control"],
                "verdict_flops": a["total_flops"] if a else "",
                "verdict_sft_actual_pct": round(a["share"] * 100, 3) if a else "",
                "fol_visits": row["grpo_visits"],
                "verdict_visits": a["groups"]["all"]["visits"] if a else "",
                "fol_mixed": row["mixed_groups"],
                "verdict_mixed": a["groups"]["all"]["mixed"] if a else "",
                "fol_updates": row["grpo_updates"],
                "verdict_updates": a["updates"] if a else "",
            }
        )
    assert len(rows) == 7
    return rows


def report(final):
    results, audits, info = scores(final)
    table = budget_table(results, audits)
    print(info)
    contrasts = []
    changes = []
    arms = []
    initial = []
    groups = []
    rng = np.random.default_rng(grpo_diagnosis.RANDOM_SEED)
    for e, a in audits.items():
        tag = f"after{e}"
        after = results[tag]
        print(e, *[table[e - 1]["verdict_" + m] for m in METRICS])
        for other in (f"before{e}", f"gold{e}", "sft"):
            before = results[other]
            common = {"epoch": e, "reference": other}
            changes.append({**common, **transitions(before, after)})
            for metric in METRICS:
                contrasts.append(
                    {**common, **lr_study.greedy_contrast(before, after, metric, rng)}
                )
        counts = a["matched_initial_pairs"]
        batch = list(first_groups(e))
        if groups:
            assert [x["id"] for x in batch] == [x["id"] for x in groups[:24]]
        groups.extend(batch)
        mixed = [x["mixed_under"] for x in batch]
        for method in ("verdict", "fol"):
            assert (
                mixed.count(method) + mixed.count("both")
                == a["first_" + method]["all"]["mixed"]
            )
        assert sum(x["disagreements"] for x in batch) == counts.get(
            "1_0", 0
        ) + counts.get("0_1", 0)
        initial.append(
            {
                "epoch": e,
                "draws": a["initial_batch_matched"],
                "both": counts.get("1_1", 0),
                "verdict_only": counts.get("1_0", 0),
                "fol_only": counts.get("0_1", 0),
                "neither": counts.get("0_0", 0),
                "verdict_mixed": a["first_verdict"]["all"]["mixed"],
                "fol_mixed": a["first_fol"]["all"]["mixed"],
                **{k + "_mixed_groups": mixed.count(k) for k in ("both", "neither")},
                "verdict_only_mixed_groups": mixed.count("verdict"),
                "fol_only_mixed_groups": mixed.count("fol"),
            }
        )
        arms.append(
            {
                "epoch": e,
                "tag": tag,
                "initial_lr": run.RATE,
                "verdict_reward": True,
                "share": a["share"],
                "groups": a["groups"],
            }
        )
    arms.append({"tag": "sft", "share": 1.0})
    for arm in arms:
        arm["scores"] = {
            ds: sweep.counts(results[arm["tag"]], ds) for ds in sweep_view.SETS
        }
    if audits:
        export_csv(ROOT / "contrasts.csv", contrasts)
        export_csv(ROOT / "transitions.csv", changes)
        export_csv(ROOT / "first_batch.csv", initial)
        export_csv(ROOT / "first_groups.csv", groups)
        sweep_view.reader(ROOT / "review.html", arms, results)
    export_csv(ROOT / "checkpoints.csv", sweep.table(results))
    export_csv(
        ROOT / "translations.csv",
        [
            {"checkpoint": tag, **r}
            for tag, rows in results.items()
            for r in rows.values()
        ],
    )
    export_csv(ROOT / "comparison.csv", table)
    compute.save(
        ROOT / "summary.json", {"allocations": table, "review": info, "final": final}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["queue", "audit", "status", "report"])
    p.add_argument("epoch", type=int, choices=run.EPOCHS, nargs="?")
    args = p.parse_args()
    if args.action == "audit":
        if not args.epoch:
            p.error("missing epoch")
        verdict_audit.audit(args.epoch)
    elif args.action == "queue":
        queue()
    else:
        report(args.action == "report")
