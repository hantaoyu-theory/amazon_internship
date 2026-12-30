"""Check the saved results, unpack records, or prepare a separate training directory."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import tarfile
import tempfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXED = Path("runs/substitution_fixed")
DATA = Path("data/proverqa_release_v1/train")
BUNDLES = Path("bundles")
SEEDS = (73, 137, 293)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest(path):
    entries = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        target = Path(name)
        if target.is_absolute() or ".." in target.parts or target in entries:
            raise ValueError(name)
        entries[target] = digest
    return entries


def check(path, digest):
    if sha(path) != digest:
        raise ValueError(f"SHA-256 mismatch for {path}")


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def rows(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def read(path):
    return json.loads(path.read_bytes())


def verify():
    if not __debug__:
        raise RuntimeError("Run verification without the -O flag.")
    hashes = manifest(BUNDLES / "SHA256SUMS")
    for path, digest in hashes.items():
        check(path, digest)
    ids = [r["id"] for r in rows(DATA / "prompts.jsonl")]
    assert len(ids) == len(set(ids)) == 4325
    for file in ["fol", "verdicts"]:
        assert ids == [r["id"] for r in rows(DATA / (file + ".jsonl"))]
    expanded = Path("data/proverqa_expanded_v1")
    dev = {x["id"]: x["verdict"] for x in rows(expanded / "dev/verdicts.jsonl")}
    test = {x["id"] for x in rows(expanded / "test/verdicts.jsonl")}
    assert len(dev) == 150 and len(test) == 300 and not set(dev) & test
    assert not (set(dev) | test) & set(ids)
    groups = defaultdict(list)
    for row in table(FIXED / "translations.csv"):
        groups[int(row["seed"]), int(row["m"]), int(row["x"])].append(row)
    by_seed = {}
    traces = {}
    for seed in SEEDS:
        d = read(FIXED / f"s{seed}/design.json")
        assert len(set(d["gold"])) == len(d["gold"]) == 512
        assert len(set(d["verdict"])) == len(d["verdict"]) == 2048
        assert not set(d["gold"]) & set(d["verdict"])
        assert set(d["gold"] + d["verdict"]) <= set(ids)
        by_seed[seed] = d
        traces.update(manifest(BUNDLES / f"rollouts-s{seed}.sha256"))
    stats = list(table(FIXED / "summary.csv"))
    assert len(groups) == len(stats) == 39
    counts = {}
    for point in table(FIXED / "accuracy_points.csv"):
        p = Path(point["path"])
        check(p / "dev.jsonl", point["outputs"])
        meta = read(p / "evaluation.json")
        assert (
            meta["outputs"] == point["outputs"] and meta["adapter"] == point["adapter"]
        )
        result = rows(p / "dev.jsonl")
        assert len(result) == len({r["id"] for r in result}) == len(dev)
        score = sum(r["prediction"] == dev[r["id"]] for r in result)
        assert int(point["correct"]) == score
        counts[p] = score
    pending = visits = 0
    for stat in stats:
        seed, m, x = (int(stat[k]) for k in ("seed", "m", "x"))
        d = by_seed[seed]
        p = FIXED / f"s{seed}/n{m}" / stat["arm"]
        rec, done = read(p / "recipe.json"), read(p / "done.json")
        check(p / "train.jsonl", done["train"])
        assert rec["seed"] == seed and rec["n"] == m and rec["design"] == d["spec"]
        if x:
            assert rec["reward"] == "verdict" and rec["unique"] == x
            assert rec["start"] == read(p.parent / "sft/done.json")["adapter"]
            assert rec["ids"][:x] == d["verdict"][:x]
            assert set(rec["ids"]) == set(d["verdict"][:x])
            assert done["rollouts"] == traces[p / "rollouts.jsonl"]
            assert abs(done["stage_flops"] / d["R"] - 1) <= 0.01
            visits += rec["visits"]
        else:
            assert rec == d["sft"][str(m)] and rec["ids"] == d["gold"][:m]
            assert abs(done["stage_flops"] / d["C"] - 1) <= 0.001
        items = groups.pop((seed, m, x))
        assert len(items) == len(dev) and int(stat["correct"]) == counts[p]
        for r, y in zip(items, rows(p / "dev.jsonl"), strict=True):
            assert (r["id"], r["text"], r["prediction"]) == (
                y["id"],
                y["text"],
                y["prediction"],
            )
            assert r["verdict"] == dev[r["id"]]
        n = sum(r["reading"] == "pending" for r in items)
        assert int(stat["pending"]) == n
        pending += n
        strict = sum(r["reading"] == "faithful" for r in items)
        both = sum(
            r["reading"] == "faithful" and r["prediction"] == dev[r["id"]]
            for r in items
        )
        assert stat["faithful"] == ("" if n else str(strict))
        assert stat["both"] == ("" if n else str(both))
    assert not groups and len(traces) == 26
    print(
        f"Verified {len(hashes)} files, {len(ids)} training IDs, {len(counts)} evaluated policies."
    )
    print(
        f"{len(stats)} endpoints, {visits * 4:,} rollouts, {pending} endpoint readings pending."
    )


def restore(names):
    archive_hashes = manifest(BUNDLES / "SHA256SUMS")
    for name in names:
        archive = BUNDLES / (name + ".tar.xz")
        index = BUNDLES / (name + ".sha256")
        for src in [archive, index]:
            check(src, archive_hashes[src])
        members = manifest(index)
        count = len(members)
        with tarfile.open(archive, "r|xz") as tf:
            for entry in tf:
                dst = Path(entry.name)
                if (
                    not entry.isfile()
                    or dst not in members
                    or not dst.resolve().is_relative_to(HERE)
                ):
                    raise ValueError(entry.name)
                digest = members.pop(dst)
                if dst.exists():
                    check(dst, digest)
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=dst.parent) as tmp:
                    with tf.extractfile(entry) as handle:
                        shutil.copyfileobj(handle, tmp)
                    tmp.flush()
                    check(Path(tmp.name), digest)
                    os.link(tmp.name, dst)
                dst.chmod(entry.mode & 0o755)
        if members:
            raise ValueError(f"Incomplete archive {name}")
        print(f"{name} verified {count} files")


def prepare(dest):
    if dest.exists() or dest.is_relative_to(HERE):
        raise ValueError("Choose a new directory outside verifier_lab.")
    verify()
    dest.mkdir(parents=True)
    # Copy the working code, split data and earlier English judgments only.
    # The published endpoints and their completion markers stay in the checkout.
    for src in sorted(Path(".").iterdir()):
        if src.is_file() and src.suffix in (".py", ".sh", ".txt", ".md", ".json"):
            shutil.copy2(src, dest / src)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".ruff_cache", "original")
    for src in map(
        Path,
        [
            "supervision",
            "paper",
            "archive/opsd_autoformal/core",
            "data/proverqa_release_v1/train",
            "data/proverqa_expanded_v1/dev",
            "data/supervision_baseverb_v2/proverqa/dev",
        ],
    ):
        shutil.copytree(src, dest / src, ignore=ignore)
    prior = [Path("runs/solo_sft/s73/design.json")]
    for group in [
        "clean192/s73/sweep",
        "solo_sft",
        "fixed_sft",
        "prover_curve",
        "verdict_curve",
        "substitution",
    ]:
        prior.extend((Path("runs") / group).rglob("translations.csv"))
    for src in prior:
        (dest / src.parent).mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest / src)
    (dest / "models").mkdir()
    (dest / "logs").mkdir()
    config = dest / "reference-designs"
    config.mkdir()
    for seed in SEEDS:
        shutil.copy2(FIXED / f"s{seed}/design.json", config / f"s{seed}.json")
    print(f"Prepared {dest}. No training was started.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("verify")
    commands.add_parser("prepare").add_argument("directory", type=Path)
    choices = sorted(p.name[:-7] for p in (HERE / BUNDLES).glob("*.tar.xz"))
    commands.add_parser("restore").add_argument(
        "groups", nargs="+", choices=choices + ["all"]
    )
    args = parser.parse_args()
    if args.action == "prepare":
        dest = args.directory.expanduser().resolve()
    os.chdir(HERE)
    if args.action == "verify":
        verify()
    elif args.action == "restore":
        restore(choices if "all" in args.groups else args.groups)
    else:
        prepare(dest)


if __name__ == "__main__":
    main()
