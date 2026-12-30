"""Build isolated context, FOL, and answer channels, keyed by stable IDs."""

import collections
import hashlib
import json
import random
import re
from pathlib import Path

from .raw import pronto, prover, pw
from .solver import leaves, parse, proofwriter, solve

OUT = Path("data/supervision")
REPAIRS = {
    "easy:7": ("resolves_conflict_peacefully", "resolves_conflicts_peacefully"),
    "easy:370": ("is_narcissistic", "narcissistic"),
    "medium:166": ("create_a_lasting_legacy", "create_lasting_legacy"),
    "medium:214": ("contaminated_water", "drink_contaminated_water"),
    "medium:220": ("keeps_promises", "keep_promises"),
    "medium:223": ("is_innovative", "innovative"),
    "medium:262": ("seeks_new_skills", "seek_new_skills"),
    "medium:263": ("is_entomologist", "entomologist"),
    "medium:268": ("¬values_privacy", "introverted"),
    "medium:323": ("conducts_experiments", "conduct_experiments"),
    "medium:355": ("pursues_material_wealth", "pursue_material_wealth"),
    "medium:401": ("lives_in_coral", "live_in_coral"),
    "medium:411": ("rapid_reproduction", "reproduces_rapidly"),
    "hard:411": ("create_masterpieces", "creates_masterpieces"),
    "hard:473": ("pays_attention", "pays_attention_to_details"),
}


def fix(diff, k, fs, q):
    a, b = REPAIRS[f"{diff}:{k}"]

    def rename(s):
        return re.sub(r"(?<!\w)" + a + r"(?=\()", b, s)

    return list(map(rename, fs)), rename(q)


# Restrict renaming to reviewed pairs occurring together in the same example.
ALIAS_PAIRS = [
    tuple(line.split())
    for line in Path(__file__)
    .with_name("proverqa_aliases.tsv")
    .read_text()
    .splitlines()
]


def normalize(fs, q):
    names = {p for f in fs + [q] for _, p, args in leaves(parse(f)[1])}
    mapping = {a: b for a, b in ALIAS_PAIRS if a in names and b in names}
    assert not set(mapping).intersection(mapping.values())

    def rename(f):
        return re.sub(
            r"\b[A-Za-z_][A-Za-z0-9_]*(?=\()", lambda m: mapping.get(m[0], m[0]), f
        )

    return mapping, list(map(rename, fs)), rename(q)


def parts():
    rng = random.Random(0)
    for diff in ["easy", "medium", "hard"]:
        data = list(prover(diff))
        rng.shuffle(data)
        for split, rows in [
            ("test", data[:100]),
            ("dev", data[100:150]),
            ("train", data[150:]),
        ]:
            yield "proverqa", split, diff, rows
    for sp in ("train", "dev", "test"):
        yield "proofwriter", sp, sp, pw(sp)
        src = sp if sp != "dev" else "validation"
        yield "prontoqa", sp, src, pronto(src)


def write(f, row):
    print(json.dumps(row, ensure_ascii=False, separators=(",", ":")), file=f)


def main():
    import contextlib

    OUT.mkdir(exist_ok=True, parents=True)
    with contextlib.ExitStack() as stack:
        files = {}

        def out(key):
            if key not in files:
                path = OUT / (key + ".jsonl")
                path.parent.mkdir(parents=True, exist_ok=True)
                files[key] = stack.enter_context(path.open("w"))
            return files[key]

        stats = collections.defaultdict(collections.Counter)
        seen = collections.defaultdict(set)
        contexts = collections.defaultdict(set)
        multiplicity = collections.defaultdict(collections.Counter)
        ids = set()
        repairs = 0
        for name, split, src, worlds in parts():
            base = f"{name}/{split}/"
            count = stats[base[:-1]]
            for key, ctx, fs, qs in worlds:
                world = f"{name}:{src}:{key}"
                if name == "proverqa" and f"{src}:{key}" in REPAIRS:
                    old = fs[:]
                    oldq = qs[0][2]
                    fs, q = fix(src, key, fs, oldq)
                    qs[0] = (*qs[0][:2], q, *qs[0][3:])
                    write(
                        out("proverqa_repairs"),
                        {
                            "world": world,
                            "context": ctx,
                            "query": qs[0][1],
                            "before": old,
                            "after": fs,
                            "old_query": oldq,
                            "new_query": q,
                            "original_solver": solve(old, [oldq])[0],
                            "source_label": qs[0][3],
                        },
                    )
                    count["repairs"] += 1
                    repairs += 1
                if name == "proverqa":
                    oldq = qs[0][2]
                    mapping, normalized, q = normalize(fs, oldq)
                    if mapping:
                        assert solve(fs, [oldq]) == solve(normalized, [q])
                        write(
                            out("proverqa_normalizations"),
                            {
                                "world": world,
                                "context": ctx,
                                "query": qs[0][1],
                                "mapping": mapping,
                                "before": fs,
                                "after": normalized,
                                "old_query": oldq,
                                "new_query": q,
                            },
                        )
                        count["normalized"] += 1
                        fs = normalized
                        qs[0] = (*qs[0][:2], q, *qs[0][3:])
                sig = tuple(sorted(fs))
                assert sig not in seen[name], world
                seen[name].add(sig)
                formulas = [q[2] for q in qs]
                if name == "proofwriter":
                    distinct = set(formulas)
                    assert len(distinct) == len(formulas), world
                    count["negation_pairs"] += sum(
                        "¬" + q in distinct for q in distinct
                    )
                classical = solve(fs, formulas)
                vals = (
                    proofwriter(fs, formulas)
                    if name.startswith("proofwriter")
                    else classical
                )
                assert ctx not in contexts[name], world
                contexts[name].add(ctx)
                multiplicity[base[:-1]][len(qs)] += 1
                count["worlds"] += 1
                for (qid, nl, q, y, d), v, c in zip(qs, vals, classical, strict=True):
                    rid = f"{world}:{qid}"
                    assert rid not in ids
                    ids.add(rid)
                    assert y == v and y in ("True", "False", "Unknown"), (rid, y, v)
                    count["questions"] += 1
                    count[y] += 1
                    write(
                        out(base + "prompts"),
                        {"id": rid, "world": world, "context": ctx, "statement": nl},
                    )
                    write(
                        out(base + "fol"), {"id": rid, "premises": fs, "conclusion": q}
                    )
                    write(out(base + "verdicts"), {"id": rid, "verdict": y})
                    write(
                        out(base + "audit"),
                        {"id": rid, "difficulty": d, "solver": v, "classical": c},
                    )
                    if y != c:
                        count["classical_mismatch"] += 1
                        write(
                            out("classical_mismatches"),
                            {"id": rid, "native": v, "classical": c},
                        )
            print(base, dict(count), flush=True)
    assert repairs == 15
    hashes = {
        key + ".jsonl": hashlib.sha256(
            (OUT / (key + ".jsonl")).read_bytes()
        ).hexdigest()
        for key in sorted(files)
    }
    manifest = {
        "stats": stats,
        "questions": len(ids),
        "worlds": sum(map(len, contexts.values())),
        "questions_per_world_histogram": {
            k: dict(sorted(c.items())) for k, c in multiplicity.items()
        },
        "repairs": repairs,
        "source_revisions": {
            k: v
            for k, v in json.loads(Path("revisions.json").read_text()).items()
            if k
            in (
                "opendatalab/ProverQA",
                "hitachi-nlp/proofwriter_processed_OWA",
                "extraordinarylab/pronto-qa",
            )
        },
        "sha256": hashes,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    Path("supervision/manifest.json").write_text(json.dumps(manifest, indent=2))
    print(len(ids), "unique questions verified")


if __name__ == "__main__":
    main()
