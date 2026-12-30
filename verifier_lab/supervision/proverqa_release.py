"""Package the screened training split, two post-audit corrections and the full bank."""

import csv
import json
import random
import zipfile
from collections import Counter
from pathlib import Path

from . import proverqa_expanded as bank

ROOT = bank.ROOT
OUT = Path("data/proverqa_release_v1")
ARCHIVE = Path("data/proverqa-expanded.zip")
NOTES = Path("paper/faithfulness/proverqa_spot.tsv")
N = 60
SEED = 7301
CORRECTIONS = {
    "provergen:train:168:q": {
        7: (
            "(master_arithmancer(Bear)) → (preserve_universal_balance(Bear) ∧ command_respect_from_others(Bear))",
            "master_arithmancer(Bear) ∧ preserve_universal_balance(Bear) ∧ command_respect_from_others(Bear)",
        )
    },
    "provergen:train:1860:q": {
        i: (
            f"open_expression_of_emotions({name}) → (confident({name}) ∧ value_honesty({name}))",
            f"open_expression_of_emotions({name}) ∧ expression_suggests_confidence({name}) ∧ expression_suggests_valuing_honesty({name})",
        )
        for i, name in [(2, "Mariam"), (5, "Travis")]
    },
}


def load(name):
    return {x["id"]: x for x in bank.lines(ROOT / "train" / (name + ".jsonl"))}


def sample():
    selected = json.loads((ROOT / "eligible_train_ids.json").read_text())
    random.Random(SEED).shuffle(selected)
    return selected[:N]


def package():
    p, f, v, a = map(load, ("prompts", "fol", "verdicts", "audit"))
    manifest = json.loads((ROOT / "manifest.json").read_text())
    assert manifest["z3"] and all(
        bank.sha(ROOT / k) == h for k, h in manifest["files"].items()
    )
    eligible = json.loads((ROOT / "eligible_train_ids.json").read_text())
    with NOTES.open() as file:
        report = list(csv.DictReader(file, delimiter="\t"))
    assert [int(row["pos"]) for row in report] == list(range(1, N + 1))
    selected = sample()
    check_dir = Path("runs/provergen/spot")
    if (check_dir / "examples.jsonl").is_file():
        for i, (uid, row) in enumerate(
            zip(selected, bank.lines(check_dir / "examples.jsonl"), strict=True), 1
        ):
            assert row["pos"] == i
            assert all(
                row[k] == {**p[uid], **f[uid]}[k]
                for k in ("context", "statement", "premises", "conclusion")
            )
    assert {
        uid
        for uid, item in zip(selected, report, strict=True)
        if item["reading"] == "error"
    } == set(CORRECTIONS)
    blind = [dict(id=k, **item) for k, item in zip(selected, report, strict=True)]
    print(Counter(x["reading"] for x in blind))
    errata = []
    for uid, updates in CORRECTIONS.items():
        item = f[uid]
        before = bank.native(item["premises"], item["conclusion"])
        for index, (old, new) in updates.items():
            assert item["premises"][index - 1] == old
            item["premises"][index - 1] = new
            errata.append({"id": uid, "line": index, "previous": old, "revised": new})
        after = bank.native(item["premises"], item["conclusion"])
        bank.crosscheck((uid, item["premises"], item["conclusion"], after))
        print(uid, before, after, v[uid]["verdict"])
        assert after == before == v[uid]["verdict"]
        a[uid]["flags"] = sorted(set(a[uid]["flags"]) | {"post_audit_edit"})
        a[uid]["notes"].append(
            "Post-audit edit. See errata.jsonl. The revised reading has not been independently reassessed."
        )
    for name, values in (("prompts", p), ("fol", f), ("verdicts", v), ("audit", a)):
        bank.write(OUT / "train" / (name + ".jsonl"), [values[uid] for uid in eligible])
    bank.write(OUT / "errata.jsonl", errata)
    bank.write(OUT / "blind_review.jsonl", blind)
    bank.write(
        OUT / "excluded.jsonl", [item for item in a.values() if not item["eligible"]]
    )
    for filename in ("prompts", "verdicts"):
        assert bank.lines(OUT / "train" / (filename + ".jsonl")) == [
            r
            for r in bank.lines(ROOT / "train" / (filename + ".jsonl"))
            if a[r["id"]]["eligible"]
        ]
    files = {f"frozen/{p.relative_to(ROOT)}": p for p in ROOT.rglob("*") if p.is_file()}
    files.update({f"screened/{p.relative_to(OUT)}": p for p in OUT.rglob("*.jsonl")})
    files["README.md"] = Path("supervision/PROVERQA_EXPANDED.md")
    files["audit.tsv"] = NOTES
    sums = "".join(
        f"{bank.sha(path)}  {name}\n" for name, path in sorted(files.items())
    )
    with zipfile.ZipFile(ARCHIVE, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for key, path in sorted(files.items()):
            archive.writestr(
                zipfile.ZipInfo(key),
                path.read_bytes(),
                compress_type=zipfile.ZIP_DEFLATED,
            )
        archive.writestr(zipfile.ZipInfo("SHA256SUMS"), sums)
    with zipfile.ZipFile(ARCHIVE) as z:
        assert z.testzip() is None and all(
            z.read(k) == v.read_bytes() for k, v in files.items()
        )
    ARCHIVE.with_suffix(".zip.sha256").write_text(
        f"{bank.sha(ARCHIVE)}  {ARCHIVE.name}\n"
    )
    print(len(eligible), len(files), ARCHIVE.stat().st_size, bank.sha(ARCHIVE))


if __name__ == "__main__":
    package()
