"""Create an independently verified version of the complete three-dataset bank."""

import hashlib
import itertools
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from . import naming, solver
from .benchmark import SETS, render

SOURCE = Path("data/supervision")
CLEAN = Path("data/supervision_baseverb_v2")
SPLITS = ("train", "dev", "test")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rules():
    return {name: digest(Path(__file__).with_name(name)) for name in ("naming.py",)}


def read(path):
    return json.loads(path.read_text())


def write(stream, value):
    print(json.dumps(value, ensure_ascii=False, separators=(",", ":")), file=stream)


def pairs(names):
    return sum(
        w.partition("_")[0] + "s" + w[len(w.partition("_")[0]) :] in names
        for w in names
    )


def clean_split(ds, src, dest):
    dest.mkdir(parents=True)
    for name in ("prompts", "verdicts", "audit"):
        shutil.copyfile(src / f"{name}.jsonl", dest / f"{name}.jsonl")
    before = set()
    after = set()
    tally = Counter(questions=0, worlds=0, changed=0, blocked=0, verdicts_checked=0)
    native = solver.proofwriter if ds == "proofwriter" else solver.solve
    with (
        (src / "fol.jsonl").open() as f,
        (src / "prompts.jsonl").open() as p,
        (src / "verdicts.jsonl").open() as v,
        (dest / "fol.jsonl").open("w") as out,
        (dest / "renames.jsonl").open("w") as log,
    ):
        records = zip(
            map(json.loads, f), map(json.loads, p), map(json.loads, v), strict=True
        )
        seen = set()
        for world, group in itertools.groupby(records, key=lambda x: x[1]["world"]):
            assert world not in seen
            seen.add(world)
            tally["worlds"] += 1
            items = list(group)
            common = items[0][0]["premises"]
            assert all(r["premises"] == common for r, _, _ in items)
            names = naming.symbols(common + [r["conclusion"] for r, _, _ in items])
            before.update(names)
            table, blocked = naming.mapping(ds, names)
            after.update(table.get(name, name) for name in names)
            inverse = {target: original for original, target in table.items()}
            assert len(table) == len(inverse)
            if table or blocked:
                write(
                    log,
                    {
                        "world": world,
                        "rename": dict(sorted(table.items())),
                        "blocked": sorted(blocked),
                    },
                )
            tally["blocked"] += len(blocked)
            prem = [naming.rename(line, table) for line in common]
            queries = [naming.rename(r["conclusion"], table) for r, _, _ in items]
            assert [naming.rename(line, inverse) for line in prem] == common
            # Replay the complete world under the dataset's original semantics.
            solved = native(prem, queries)
            for (r, prompt, answer), query, value in zip(
                items, queries, solved, strict=True
            ):
                assert r["id"] == prompt["id"] == answer["id"]
                assert naming.rename(query, inverse) == r["conclusion"]
                assert answer["verdict"] == value, (r["id"], value)
                tally["verdicts_checked"] += 1
                cleaned = {"id": r["id"], "premises": prem, "conclusion": query}
                original = render(r)
                text = render(cleaned)
                assert naming.clean_text(ds, original) == text, r["id"]
                assert naming.clean_text(ds, text) == text
                assert naming.rename(text, inverse) == original
                tally["questions"] += 1
                tally["changed"] += int(text != original)
                write(out, cleaned)
    return dict(
        tally,
        before=len(before),
        after=len(after),
        plus_s_before=pairs(before),
        plus_s_after=pairs(after),
    )


def verify(root=CLEAN):
    info = read(root / "manifest.json")
    assert info["rules"] == rules() and info["version"] == naming.VERSION
    for name, expected in info["sha256"].items():
        assert digest(root / name) == expected, name
    return info


def build():
    if CLEAN.exists():
        verify()
        return
    source = read(SOURCE / "manifest.json")
    for name, expected in source["sha256"].items():
        assert digest(SOURCE / name) == expected
    with tempfile.TemporaryDirectory(dir=CLEAN.parent) as tmp:
        root = Path(tmp) / "bank"
        stats = {}
        for ds in SETS:
            for split in SPLITS:
                key = f"{ds}/{split}"
                meta = clean_split(ds, SOURCE / key, root / key)
                assert meta["questions"] == source["stats"][key]["questions"]
                assert meta["worlds"] == source["stats"][key]["worlds"]
                stats[key] = meta
                print(key, meta, flush=True)
        assert sum(r["questions"] for r in stats.values()) == source["questions"]
        info = {
            "version": naming.VERSION,
            "source_sha256": digest(SOURCE / "manifest.json"),
            "rules": rules(),
            "stats": stats,
            "questions": source["questions"],
            "worlds": source["worlds"],
            "sha256": {
                str(p.relative_to(root)): digest(p)
                for p in sorted(root.glob("*/*/*.jsonl"))
            },
        }
        (root / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
        verify(root)
        root.rename(CLEAN)


if __name__ == "__main__":
    build()
