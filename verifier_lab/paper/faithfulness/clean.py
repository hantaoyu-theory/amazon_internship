"""Compare both cleaned endpoints. Reuse existing readings only after checking identity."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from supervision import benchmark, clean_names, compute, naming
from supervision import clean_run as run
from supervision.binary_reward import check

from . import binary, paired
from .binary_diagnostics import renaming

ROOT = run.ROOT
ARMS = {"Continued SFT": run.SFT, "SFT + GRPO": run.MODEL}
NOTES = Path(__file__).with_suffix(".tsv")


def extra():
    notes = {}
    with NOTES.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            key = (row.pop("id"), row.pop("text_sha256"))
            assert key not in notes and row["reading"] in {
                "faithful",
                "error",
                "qualified",
            }
            assert (
                row["query_reading"] == "faithful"
                or row["query_reading"] == row["reading"] == "error"
            )
            assert row["reading_note"].strip()
            notes[key] = row
    return notes


def index(sources):
    notes, _ = binary.reviews(sources)
    raw = {}

    def add(k, x):
        key = paired.identity(k, x)
        assert key in notes
        raw[key] = x["text"]

    for items in paired.load_runs(sources).values():
        for k, x in items.items():
            add(k, x)
    for folder in binary.METHODS.values():
        for x in binary.candidates(folder, sources):
            add(x["id"], x)
    assert raw.keys() == notes.keys()
    known = defaultdict(list)
    for (k, digest), text in raw.items():
        clean = naming.clean_text(sources[k]["dataset"], text)
        known[k, clean].append((digest, text))
    return notes, known


def lookup(k, item, notes, known):
    key = paired.identity(k, item)
    if key in notes:
        return notes[key], key[1], {}
    ds = k.split(":")[0]
    text = item["text"]
    candidates = known[k, naming.clean_text(ds, text)]
    possibilities = []
    for digest, old in candidates:
        mapping = renaming(old, text)
        if mapping and naming.rename(old, mapping) == text:
            possibilities.append((len(mapping), digest, mapping))
    if not possibilities:
        return None, None, None
    if len({notes[k, h]["reading"] for _, h, _ in possibilities}) > 1:
        return None, None, None
    _, digest, mapping = min(possibilities)
    return notes[k, digest], digest, mapping


def prepare():
    sources = paired.source_views()
    notes, known = index(sources)
    fresh = extra()
    seen = {}
    for root in ARMS.values():
        if not (root / "dev.metrics.json").exists():
            continue
        for x in binary.candidates(root, sources):
            k = x["id"]
            seen[paired.identity(k, x)] = x
    pending = []
    changes = []
    for key, x in sorted(seen.items()):
        if key in fresh:
            continue
        k, digest = key
        note, old, table = lookup(k, x, notes, known)
        if table:
            changes.append(
                {
                    "id": k,
                    "text_sha256": digest,
                    "prior_sha256": old,
                    "rename": table,
                    "prior_reading": note["reading"],
                }
            )
        if note is None:
            s = sources[k]
            pending.append(
                {
                    "id": k,
                    "text_sha256": digest,
                    "context": s["context"],
                    "statement": s["statement"],
                    "text": x["text"],
                }
            )
    compute.save(ROOT / "name_changes.json", changes)
    compute.save(ROOT / "pending.json", pending)
    print(
        "Fresh reviews required",
        len(pending),
        "pure naming variants",
        len(changes),
        "distinct outputs",
        len(seen),
    )
    print(Counter(r["id"].split(":")[0] for r in pending))


def display(start, stop):
    items = run.read(ROOT / "pending.json")
    prev = None
    for n, item in enumerate(items[start:stop], start):
        k = item["id"]
        print(n, k, item["text_sha256"][:10])
        if k != prev:
            print(item["context"], item["statement"], sep="\n")
        print(item["text"])
        prev = k


def annotated():
    sources = paired.source_views()
    notes, known = index(sources)
    fresh = extra()
    used = set()
    with run.cleaned():
        bank = {
            ds: {r["id"]: r for r in benchmark.rows(ds, "dev", "fol")}
            for ds in benchmark.SETS
        }
    results = {}
    for method, root in ARMS.items():
        rows = binary.candidates(root, sources)
        structure = run.read(root / "dev.structure.json")
        out = {}
        for x in rows:
            k = x["id"]
            ds = x["dataset"]
            s = sources[k]
            key = paired.identity(k, x)
            note, prior, table = lookup(k, x, notes, known)
            if key in fresh:
                note, prior, table = fresh[key], "", {}
                used.add(key)
                provenance = "new reading"
            elif table:
                provenance = "checked renaming"
            elif note is not None:
                provenance = "identical text"
            else:
                raise ValueError(f"Unreviewed output {key}")
            raw = x["text"]
            text = naming.clean_text(ds, raw)
            ref = benchmark.render(bank[ds][k])
            assert naming.clean_text(ds, benchmark.render(s["ref"])) == ref
            pred = benchmark.outcome(ds, raw)
            assert pred == x["prediction"] == benchmark.outcome(ds, text)
            valid = pred in ("True", "False", "Unknown")
            x["structure"] = valid and benchmark.matches(raw, bank[ds][k])
            assert x["structure"] == structure[k]
            reward, why = check(ds, ref, text)
            if reward:
                assert pred == s["verdict"]
            out[k] = {
                "method": method,
                "dataset": ds,
                "id": k,
                "context": s["context"],
                "statement": s["statement"],
                "text": raw,
                "text_sha256": key[1],
                "cleaned_output": text,
                "cleaned_reference": ref,
                "verdict": s["verdict"],
                "prediction": pred,
                "correct": pred == s["verdict"],
                "valid": valid,
                "equivalent": reward,
                "z3_reason": why,
                "faithful": note["reading"] == "faithful",
                **note,
                "review": provenance,
                "previous_sha256": prior,
                "previous_to_current": json.dumps(table, sort_keys=True),
            }
        assert benchmark.metrics(rows) == run.read(root / "dev.metrics.json")
        results[method] = out
    assert used == set(fresh)
    return results


def reader(results, path, *, evaluation="Merged BF16 weights"):
    groups = [
        [results[m][key] for m in ARMS] for key in sorted(next(iter(results.values())))
    ]
    groups.sort(key=lambda x: (x[0]["faithful"] == x[1]["faithful"], x[0]["dataset"]))
    assert len(groups) == 96 and all(a["id"] == b["id"] for a, b in groups)
    text = json.dumps(groups, ensure_ascii=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    template = Path(__file__).with_name("clean_reader.html").read_text()
    assert template.count("__ROWS__") == 1 and template.count("__EVALUATION__") == 1
    compute.save(
        path, template.replace("__EVALUATION__", evaluation).replace("__ROWS__", text)
    )


def report():
    results = annotated()
    previous = run.read(run.ROOT / "initial/audit.json")
    summary = {}
    audits = {}
    for m, folder in ARMS.items():
        audit = run.read(folder / "audit.json")
        assert audit["matched"] and audit["prefix_sha256"] == previous["adapter_sha256"]
        assert audit["prefix_flops"] == previous["flops"]
        assert audit["adapter_sha256"] == clean_names.digest(
            folder / "adapter_model.safetensors"
        )
        audits[m] = audit
        summary[m] = {}
        for ds in (*benchmark.SETS, "all"):
            group = [r for r in results[m].values() if ds in ("all", r["dataset"])]
            counts = binary.summarize(group)
            del counts["previously_reviewed"]
            counts.update(
                {
                    s: sum(x["review"] == s for x in group)
                    for s in ("new reading", "identical text", "checked renaming")
                }
            )
            summary[m][ds] = counts
    sft, grpo = results.values()
    changes = {
        measure: binary.paired_counts(sft, grpo, measure)
        for measure in ("correct", "faithful", "equivalent")
    }
    different = [k for k in sft if sft[k]["text"] != grpo[k]["text"]]
    rows = [results[m][k] for k in sorted(sft) for m in ARMS]
    reviewed = {}
    for row in rows:
        key = (row["id"], row["text_sha256"])
        label = (row["review"], row["reading"], row["query_reading"])
        assert reviewed.setdefault(key, label) == label
    info = {
        "summary": summary,
        "grpo_vs_sft": changes,
        "changed_text": different,
        "changed_verdict": [
            k for k in sft if sft[k]["prediction"] != grpo[k]["prediction"]
        ],
        "distinct_reviews": dict(Counter(x[0] for x in reviewed.values())),
        "training": audits,
        "development_sha256": {
            m: clean_names.digest(p / "dev.jsonl") for m, p in ARMS.items()
        },
    }
    compute.save(ROOT / "comparison.json", info)
    reader(results, ROOT / "review.html")
    binary.export_csv(ROOT / "translations.csv", rows)
    binary.export_csv(
        ROOT / "summary.csv",
        [
            {"method": m, "dataset": ds, **rc}
            for m, st in summary.items()
            for ds, rc in st.items()
        ],
    )
    print(json.dumps(changes, indent=2))
    print("Distinct texts per ID", len({(x["id"], x["text"]) for x in rows}))
    print("Changed outputs", len(different))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "display", "report"))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=5)
    args = parser.parse_args()
    if args.action == "display":
        display(args.start, args.stop)
    elif args.action == "prepare":
        prepare()
    else:
        report()
