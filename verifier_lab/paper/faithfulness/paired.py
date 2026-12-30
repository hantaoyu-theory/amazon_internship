"""Replay the six SFT-based dev runs and join the recorded English reviews.

From the repository root, run python -m paper.faithfulness.paired.
"""

import csv
import hashlib
import json
import re
from collections import Counter

from supervision.benchmark import SETS, outcome
from supervision.fidelity import matches

from .check import DIGEST, ROOT, RUN, readings, source_views
from .export import DEST, write_csv

METHODS = {"sft": "SFT", "sft_grpo": "SFT + RL", "sft_opd": "SFT + OPD"}
HASHES = {
    (
        192,
        "sft_grpo",
    ): "4f26fd8345af2bd69b56001f11e8835693073c0f2359a922baa3eb28248b2edb",
    (
        192,
        "sft_opd",
    ): "f766655e08c9e584e71e7fde822c433a18f2731a9767160aae661ebd201e6073",
    (
        768,
        "sft_grpo",
    ): "cedd53c0f1211173c646effedf7c0da36f55ec2f1ce677c3d4c4a4fd451d29a0",
    (
        768,
        "sft_opd",
    ): "f21b1ebbdf1ec9c1eeb7d62980c66f7375a537509f84201512deb5c577453e55",
    **{(n, "sft"): h for n, h in DIGEST.items()},
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def load_runs(sources):
    runs = {}
    for (n, arm), expected in HASHES.items():
        folder = RUN / f"n{n // 3}" / arm
        raw = (folder / "dev.jsonl").read_bytes()
        if digest(raw) != expected:
            raise ValueError(f"Changed generations in {folder}")
        saved = json.loads((folder / "dev.structure.json").read_text())
        by_id = {}
        for x in map(json.loads, raw.splitlines()):
            k = x["id"]
            src = sources[k]
            if k in by_id or (x["dataset"], x["y"]) != (src["dataset"], src["verdict"]):
                raise ValueError(f"Unexpected example {k} in {folder}")
            pred = outcome(x["dataset"], x["text"])
            match = pred in {"True", "False", "Unknown"} and matches(
                x["text"], src["ref"]
            )
            if pred != x["prediction"] or match != saved[k]:
                raise ValueError(
                    f"Could not reproduce saved results for {k} in {folder}"
                )
            by_id[k] = {
                "prediction": pred,
                "correct": pred == x["y"],
                "structure": match,
                "text": x["text"],
            }
        if set(by_id) != set(sources):
            raise ValueError(f"Development set mismatch in {folder}")
        runs[n, arm] = by_id
    return runs


def identity(k, item):
    return k, digest(item["text"].encode())


def annotations(sources, runs):
    # Reuse only a full translation of the same English problem.
    old = {}
    for (n, k), note in readings(sources).items():
        key = identity(k, runs[n, "sft"][k])
        if key in old and old[key] != note:
            raise ValueError(f"Contradictory SFT readings {k}")
        old[key] = note
    new = {}
    with (ROOT / "hybrid.tsv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            key = (r.pop("id"), r.pop("text_sha256"))
            if (
                key in new
                or key in old
                or r["reading"] not in {"faithful", "qualified", "error"}
                or r["query_reading"] not in {"faithful", "error"}
                or not r["reading_note"].strip()
                or (r["query_reading"] == "error" and r["reading"] != "error")
            ):
                raise ValueError(f"Invalid reading {key}")
            new[key] = r
    expected = {identity(k, x) for run in runs.values() for k, x in run.items()}
    if expected != old.keys() | new.keys():
        raise ValueError("Reviewed and saved translations differ")
    return old, new


def align(k, text, count):
    """Map the reviewed omissions and repetitions to source rows for display only."""
    lines = text.splitlines()
    if len(lines) == count:
        return lines
    if k == "proverqa:easy:297:q":
        lines.insert(1, "[Included in P1]")
    elif k == "proofwriter:dev:AttNoneg-OWA-D5-1122:Q20":
        lines.insert(8, "[Missing]")
    elif k == "proofwriter:dev:AttNeg-OWA-D5-1047:Q4":
        lines.insert(5, "[Missing]")
    elif k == "proverqa:hard:94:q":
        lines[8:11] = [
            "[Missing P9. Repeats P5, P6 and P8 here.]\n" + "\n".join(lines[8:11])
        ]
    elif k == "proverqa:hard:86:q":
        lines[11:12] = ["[Missing P12. Repeats P4 here.]\n" + lines[11], "[Missing]"]
    if len(lines) != count:
        raise ValueError(f"Unreviewed alignment {k}")
    return lines


def audit():
    sources = source_views()
    runs = load_runs(sources)
    old, new = annotations(sources, runs)
    notes = old | new
    items = []
    for n in (768, 192):
        for k, src in sources.items():
            english = re.split(r"(?<!Dr\.)(?<=\.) ", src["context"]) + [
                src["statement"]
            ]
            item = {
                "training": n,
                "id": k,
                "dataset": src["dataset"],
                "gold": src["verdict"],
                "english": english,
                "outputs": [],
            }
            for arm, name in METHODS.items():
                x = runs[n, arm][k]
                key = identity(k, x)
                item["outputs"].append(
                    dict(
                        method=name,
                        **x,
                        **notes[key],
                        review_source="SFT" if key in old else "hybrid",
                        text_sha256=key[1],
                    )
                )
            items.append(item)
    return items


def summarize(items):
    for n in (192, 768):
        for ds in ["all", *SETS]:
            group = [
                x for x in items if x["training"] == n and ds in {"all", x["dataset"]}
            ]
            base = [x["outputs"][0] for x in group]
            for i, name in enumerate(METHODS.values()):
                arm = [x["outputs"][i] for x in group]
                counts = Counter(x["reading"] for x in arm)
                changed = Counter(
                    (x["reading"] == "faithful", y["reading"] == "faithful")
                    for x, y in zip(base, arm, strict=True)
                )
                yield {
                    "training": n,
                    "dataset": ds,
                    "method": name,
                    "n": len(group),
                    "correct": sum(x["correct"] for x in arm),
                    "faithful": counts["faithful"],
                    "qualified": counts["qualified"],
                    "error": counts["error"],
                    "correct_with_error": sum(
                        x["correct"] and x["reading"] == "error" for x in arm
                    ),
                    "structure": sum(x["structure"] for x in arm),
                    "faithful_gains_vs_sft": changed[False, True],
                    "faithful_losses_vs_sft": changed[True, False],
                }


def main():
    items = audit()
    totals = list(summarize(items))
    DEST.mkdir(parents=True, exist_ok=True)
    write_csv("paired_summary.csv", totals)
    records = []
    for item in items:
        for x in item["outputs"]:
            records.append(
                {
                    **{k: v for k, v in item.items() if k != "outputs"},
                    "english": "\n".join(item["english"]),
                    **x,
                }
            )
            x["lines"] = align(item["id"], x.pop("text"), len(item["english"]))
    write_csv("paired_translations.csv", records)
    data = json.dumps(items, ensure_ascii=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    template = (ROOT / "paired.html").read_text()
    (DEST / "paired.html").write_text(template.replace("/*RECORDS*/[]", data))
    for r in totals:
        if r["dataset"] == "all":
            print(r)


if __name__ == "__main__":
    main()
