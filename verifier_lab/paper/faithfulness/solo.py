"""Evaluate the separate continued-SFT policies and join source-level readings."""

import argparse
from collections import Counter
from functools import lru_cache
from pathlib import Path

from supervision import benchmark, binary_reward, clean_run, fixed_sft, naming
from supervision import solo_sft as run

from . import solo_templates
from . import verify_clean as checks
from .binary import export_csv

ROOT = run.ROOT
NOTES = Path(__file__).with_suffix(".tsv")
PRIOR = Path("runs/clean192/s73/sweep")
VALID = ("True", "False", "Unknown")


@lru_cache(maxsize=3)
def sources(ds):
    plan = run.read(ROOT / "design.json")["dev"][ds]
    src = run.source(ds, run.DEV, "dev")
    assert run.digest(src) == plan["sha256"]
    items = {x["id"]: dict(x) for x in src}
    with clean_run.cleaned():
        for typ in ("verdicts", "fol"):
            for x in benchmark.rows(ds, "dev", typ):
                if x["id"] in items:
                    items[x["id"]].update(x)
    assert list(items) == plan["ids"]
    for x in items.values():
        assert x["verdict"] in VALID
        assert benchmark.outcome(ds, checks.fol(x)) == x["verdict"]
        if ds != "proverqa":
            assert solo_templates.from_english(
                ds, x["context"], x["statement"]
            ) == tuple(x["premises"] + [x["conclusion"]])
    return items


def score(ds, n, refresh=False, *, study=run):
    d = study.path(ds, n)
    meta = run.read(d / "evaluation.json")
    output = d / "final.jsonl"
    summary = run.path(ds, n, root=study.ROOT) / "score.json"
    assert meta["active"] and run.sha(output) == meta["outputs_sha256"]
    assert meta["dev_sha256"] == run.read(ROOT / "design.json")["dev"][ds]["sha256"]
    assert (
        meta["dev_sha256"] == run.read(study.ROOT / "design.json")["dev"][ds]["sha256"]
    )
    if summary.exists() and not refresh:
        saved = run.read(summary)
        assert (
            meta == saved["evaluation"]
            and run.digest(saved["rows"]) == saved["checksum"]
        )
        return saved["rows"]
    audit = study.audit(ds, n)
    assert (
        meta["initial"] == audit["initial"]["adapter"]
        and meta["adapter"] == audit["continued_sft"]["adapter"]
    )
    data = sources(ds)
    rows = checks.lines(output)
    assert list(data) == run.ids(rows)
    out = []
    for i, r in enumerate(rows, 1):
        k = r["id"]
        x = data[k]
        text = r["text"]
        pred = benchmark.outcome(ds, text)
        if pred in VALID:
            p, q = benchmark.decode(text)
            assert checks.z3_verify((ds, k, p, [q], [pred])) == (ds, 1)
        cleaned = naming.clean_text(ds, text)
        ok, reason = binary_reward.check(ds, checks.fol(x), cleaned)
        if reason != "invalid":
            assert checks.independent(ds, x, cleaned) == ok
        out.append(
            {
                "dataset": ds,
                "train_n": n,
                "position": i,
                "id": k,
                "context": x["context"],
                "statement": x["statement"],
                "verdict": x["verdict"],
                "prediction": pred,
                "valid": int(pred in VALID),
                "correct": int(pred == x["verdict"]),
                "equivalent": ok,
                "z3_reason": reason,
                "text_sha256": checks.sha(text.encode()),
                "text": text,
                "tokens": r["tokens"],
            }
        )
    run.save(summary, {"evaluation": meta, "checksum": run.digest(out), "rows": out})
    return out


def key(x):
    return x["id"], x["text_sha256"]


def old(fixed=False):
    out = {}
    for file in (
        PRIOR / "translations.csv",
        PRIOR / "e1/learning_rates/translations.csv",
        PRIOR / "lr_1e-4/translations.csv",
        PRIOR / "verdict_1e-4/translations.csv",
    ):
        for r in checks.sheet(file):
            assert r["text_sha256"] == checks.sha(r["text"].encode())
            k = key(r)
            if k in out:
                assert out[k]["reading"] == r["reading"]
            out[k] = r
    if fixed:
        prior = checks.sheet(ROOT / "translations.csv")
        assert len(prior) == len(run.JOBS) * run.DEV
        for r in prior:
            assert r["reading"] in ("faithful", "qualified", "error")
            assert r["text_sha256"] == checks.sha(r["text"].encode())
            if r["method"] == "grammar":
                continue
            k = key(r)
            assert k not in out or out[k]["reading"] == r["reading"]
            out[k] = r
    return out


def annotate(rows, previous, ratings):
    pending = {}
    for r in rows:
        k = key(r)
        if k in previous:
            orig = previous[k]
            assert all(r[x] == orig[x] for x in ("context", "statement", "text"))
            label, note, method = orig["reading"], orig["reading_note"], "previous"
        elif r["dataset"] != "proverqa" and solo_templates.agrees(
            r["dataset"], r["context"], r["statement"], r["text"]
        ):
            label, note, method = (
                "faithful",
                "Every premise and the query agree with the controlled English grammar.",
                "grammar",
            )
        elif k in ratings:
            label, note, method = (
                ratings[k]["reading"],
                ratings[k]["reading_note"],
                "review",
            )
        else:
            label, note, method = "pending", "", "pending"
            if k not in pending:
                pending[k] = {
                    a: r[a]
                    for a in (
                        "dataset",
                        "position",
                        "context",
                        "statement",
                        "id",
                        "text",
                        "text_sha256",
                        "train_n",
                    )
                }
        r.update(
            reading=label,
            reading_note=note,
            method=method,
            faithful=int(label == "faithful") if note else "",
        )
    return list(pending.values())


def count(g):
    tallies = Counter(r["reading"] for r in g)
    assert len({r["id"] for r in g}) == len(g)
    return {
        "dev_n": len(g),
        **{k: sum(r[k] for r in g) for k in ("correct", "valid", "equivalent")},
        **{
            k.lower(): sum(r["prediction"] == k for r in g)
            for k in ("Invalid", "Inconsistent")
        },
        **{
            k: tallies[k] if not tallies["pending"] else ""
            for k in ("faithful", "qualified", "error")
        },
        **{
            "correct_and_" + k: sum(r["correct"] for r in g if r["reading"] == k)
            if not tallies["pending"]
            else ""
            for k in ("faithful", "qualified", "error")
        },
        "unread": tallies["pending"],
    }


def progress(study, final, *, root=ROOT):
    def cell(v):
        return str(v) if v != "" else "…"

    fixed = root == fixed_sft.ROOT
    paper = "FIXED_SFT" if fixed else "SOLO"
    text = [
        "# Continued SFT at fixed total compute"
        if fixed
        else "# Separate SFT runs on the cleaned datasets",
        "",
        "Each row starts from Qwen3-1.7B. Counts are out of 150 fixed development questions per dataset. The first 32 are the previous development sample. All numbers refer to the final continued-SFT checkpoint. "
        + (
            "Each model has a total budget of 3.2 × 10¹⁵ estimated FLOPs. The 128-example rows are reused."
            if fixed
            else "Each run uses a budget of 25 trillion estimated model FLOPs per training question."
        )
        + ("" if final else " An ellipsis means the English review is in progress."),
        "",
        "| Dataset | Train | Correct verdict | Faithful | Z3 passes | Updates | Epochs | Model FLOPs (10¹⁵) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ds in benchmark.SETS:
        for n in run.SIZES:
            x = next(
                (
                    s
                    for s in study
                    if s["dataset"] == ds and s["train_n"] == n and s["subset"] == "all"
                ),
                None,
            )
            name = {
                "proofwriter": "ProofWriter",
                "prontoqa": "ProntoQA",
                "proverqa": "ProverQA",
            }[ds]
            if x:
                text.append(
                    f"| {name} | {n} | {x['correct']} | {cell(x['faithful'])} | {x['equivalent']} | {x['steps']} | {x['epochs']:.2f} | {x['flops'] / 1e15:.4f} |"
                )
            else:
                text.append(f"| {name} | {n} | — | — | — | — | — | — |")
    text += [
        "",
        "[Scores and budgets](comparison.csv) · [English, predictions and notes](translations.csv) · [Design](design.json)",
    ]
    if final:
        text += [
            "",
            f"[Study notes](../../../paper/faithfulness/{paper}.md) · [Figure](scaling.png) · [PDF](scaling.pdf) · [Paired differences](pairs.csv) · [Translation reader](review.html)",
        ]
    run.save(root / "PROGRESS.md", "\n".join(text) + "\n")


def report(final=False, refresh=False, fixed=False):
    study = fixed_sft if fixed else run
    root = study.ROOT
    available = [
        (ds, n)
        for ds, n in study.JOBS
        if (study.path(ds, n) / "evaluation.json").is_file()
    ]
    previous = old(fixed)
    notes = checks.sheet(NOTES.with_name("fixed_sft.tsv") if fixed else NOTES)
    reviews = {key(x): x for x in notes}
    assert len(reviews) == len(notes)
    assert all(
        x["reading"] in ("faithful", "qualified", "error") and x["reading_note"]
        for x in notes
    )
    rows = [x for ds, n in available for x in score(ds, n, refresh, study=study)]
    pending = annotate(rows, previous, reviews)
    run.save(root / "pending.json", pending)
    if final:
        assert (root / "finished.json").exists() and available == study.JOBS
        assert not pending and len(rows) == 9 * run.DEV
        assert reviews.keys() == {key(x) for x in rows if x["method"] == "review"}
    summary = []
    for ds, n in available:
        a = run.read(study.path(ds, n) / "audit.json")
        sub = [x for x in rows if x["dataset"] == ds and x["train_n"] == n]
        assert len(sub) == run.DEV
        parts = {"all": sub, "previous32": sub[:32]}
        if ds == "proverqa":
            for difficulty in ["easy", "medium", "hard"]:
                parts[difficulty] = [
                    x for x in sub if x["id"].split(":")[1] == difficulty
                ]
                assert len(parts[difficulty]) == 50
        for part, group in parts.items():
            row = {
                "dataset": ds,
                "train_n": n,
                "subset": part,
                **count(group),
                "epochs": a["initial"]["epochs"] + a["continued_sft"]["epochs"],
                "steps": a["initial"]["steps"] + a["continued_sft"]["steps"],
                "flops": a["total_flops"],
                "target_flops": a["target_flops"],
            }
            if fixed:
                for stage in fixed_sft.STAGES:
                    for field in ("visits", "steps", "epochs", "flops"):
                        row[f"{stage}_{field}"] = a[stage][field]
                    row[f"{stage}_avg_batch"] = a[stage]["visits"] / a[stage]["steps"]
            summary.append(row)
            if part == "all":
                print(
                    ds,
                    n,
                    "correct",
                    row["correct"],
                    "faithful",
                    row["faithful"],
                    "Z3",
                    row["equivalent"],
                    "unread",
                    row["unread"],
                )
    if rows:
        export_csv(root / "comparison.csv", summary)
        export_csv(root / "translations.csv", rows)
    progress(summary, final, root=root)
    print(
        "Outputs",
        len(rows),
        "unique",
        len({key(x) for x in rows}),
        "pending",
        len(pending),
        dict(Counter(x["method"] for x in rows)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--final", action="store_true")
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--fixed", action="store_true")
    args = p.parse_args()
    report(args.final, args.refresh, args.fixed)
