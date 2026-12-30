"""Build a versioned ProverQA bank without modifying the source splits or answers."""

import argparse
import hashlib
import json
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

from . import (
    provergen,
    provergen_general,
    provergen_ground,
    provergen_if,
    provergen_link,
    proverqa_recheck,
    solver,
)

ROOT = Path("data/proverqa_expanded_v1")
SCRATCH = Path("runs/provergen/preview")
ORIG = proverqa_recheck.BASE
SOURCE = "proverqa"
ADDED = "provergen"
VALID = ("True", "False", "Unknown")
# An ambiguous interpretation can produce a valid formula. Keep higher-risk
# readings out of the strict eligibility list even if the verdict happens to agree.
HOLD = {
    "unsupported_query",
    "unsupported_modality",
    "unsupported_statement",
    "unresolved",
    "universal_statement",
    "inconsistent",
    "verdict_disagreement",
    "empty_context",
    "conflicting_choice",
    "compound_choice",
    "compound_conjunction",
    "unusual_clause",
    "complex_coordination",
    "unresolved_scope",
    "review",
    "incomplete",
    "ambiguous_pronoun",
    "ambiguous_coreference",
    "ambiguous_name",
    "malformed_text",
    "unclear_english",
    "approximate_biconditional",
    "approximate_quantifier",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lines(path):
    return [json.loads(t) for t in path.read_text().splitlines()]


def write(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        "".join(
            json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
            for r in rows
        )
    )
    tmp.replace(path)


@cache
def edits():
    path = Path(__file__).with_suffix(".tsv")
    out = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            if line.startswith("#") or not line:
                continue
            s, f, flags = line.split("\t")
            assert s not in out
            solver.parse(f)
            out[s] = (f, flags.split())
    return out


@cache
def translate(s):
    if s in edits():
        return *edits()[s], "review"
    for route, fn in [
        ("conditional", provergen_if.conditional),
        ("general", provergen_general.general),
        ("ground", provergen_ground.ground),
    ]:
        pair = fn(s)
        if pair:
            f, flags = pair
            solver.parse(f)
            return f, flags, route
    raise ValueError(s)


def normalized_claim(s):
    return " ".join(re.findall(r"\w+", s.lower()))


def new_rows():
    data = json.loads(provergen.SOURCE.read_text())
    for i, row in enumerate(data):
        context, q, tri = provergen.parse_question(row["instruction"])
        ss = provergen.sentences(context) + [q]
        translations = [translate(s) for s in ss]
        formulas, changes, extra = provergen_link.link([a[0] for a in translations])
        flags = {f for _, fs, _ in translations for f in fs} | set(extra)
        notes = []
        if not context:
            flags.add("empty_context")
        if solver.parse(formulas[-1])[0]:
            flags.add("universal_statement")
        issues = [
            {"line": i + 1, "flags": sorted(set(fs))}
            for i, (_, fs, _) in enumerate(translations)
            if fs
        ]
        if any(
            re.search(
                r"_(?:but|cannot|if|and_or|either|not_both|or_both|then_he|then_she|because)_",
                f,
            )
            for f in formulas
        ):
            flags.add("unresolved_scope")
        # The solver label and explanation have no role in the translator.
        label = provergen.MAP[json.loads(row["output"], strict=False)["answer"]]
        assert tri or label != "Unknown"
        world = f"provergen:train:{i}"
        yield {
            "id": world + ":q",
            "world": world,
            "split": "train",
            "source": ADDED,
            "context": context,
            "statement": q,
            "verdict": label,
            "choices": 3 if tri else 2,
            "premises": formulas[:-1],
            "conclusion": formulas[-1],
            "flags": sorted(flags),
            "notes": notes,
            "changes": changes,
            "issues": issues,
            "claims": ss,
            "routes": [route for _, _, route in translations],
        }


def originals():
    reviewed = proverqa_recheck.reviewed()
    meta = {k: (ss, old) for _, k, ss, old, _ in proverqa_recheck.sources()}
    for split in ("train", "dev", "test"):
        prompts = lines(ORIG / split / "prompts.jsonl")
        labels = lines(ORIG / split / "verdicts.jsonl")
        for p, y in zip(prompts, labels, strict=True):
            k = p["id"]
            assert y["id"] == k
            ss, old = meta[k]
            new = reviewed[k]
            diffs = [
                {"line": idx, "before": a, "after": b}
                for idx, (a, b) in enumerate(
                    zip(
                        old["premises"] + [old["conclusion"]],
                        new["premises"] + [new["conclusion"]],
                        strict=True,
                    ),
                    1,
                )
                if a != b
            ]
            yield dict(
                **p,
                split=split,
                source=SOURCE,
                choices=3,
                verdict=y["verdict"],
                **new,
                issues=[],
                changes=diffs,
                claims=ss,
                routes=["source"] * len(ss),
            )


def direct(ps, q):
    import z3

    from .equivalence import formula

    z = z3.Solver()
    z.set(timeout=8000)
    z.add(*(formula(f, {}) for f in ps))
    c = z.check()
    if c == z3.unsat:
        return "Inconsistent"
    assert c == z3.sat
    a = formula(q, {})
    pos = z.check(z3.Not(a))
    neg = z.check(a)
    assert z3.unknown not in (pos, neg)
    return "True" if pos == z3.unsat else "False" if neg == z3.unsat else "Unknown"


def native(ps, q):
    # An empty set imposes no restrictions. Use a fresh propositional tautology
    # internally, never add it to the output or to a training prompt.
    ps = ps or ["auxiliary(Witness) ∨ ¬auxiliary(Witness)"]
    bound, _ = solver.parse(q)
    if bound:
        # In this universal relational fragment the fresh witness detects failure of
        # entailment, while refuting a universal requires ruling out the universal itself.
        assert bound == ("x",) and not any("FreshWitness" in f for f in [*ps, q])
        witness = re.sub(r"\bx\b", "FreshWitness", q[2:].strip())
        hit = solver.solve(ps, [witness])[0]
        if hit in ("Inconsistent", "True"):
            return hit
        possible = solver.solve([*ps, q], [witness])[0]
        return "False" if possible == "Inconsistent" else "Unknown"
    return solver.solve(ps, [q])[0]


def crosscheck(item):
    from .audit import z3_verify

    uid, p, q, v = item
    if v == "Inconsistent" or solver.parse(q)[0]:
        assert direct(p, q) == v, uid
    else:
        assert z3_verify(("proverqa", uid, p, [q], [v])) == ("proverqa", 1)
    return uid


def audit(rows, certify):
    assert len(rows) == len({x["id"] for x in rows}) == 6500
    assert Counter(x["split"] for x in rows) == {"train": 6050, "dev": 150, "test": 300}
    seen = {}
    pairs = set()
    seen_sentences = {
        normalized_claim(s) for x in rows if x["split"] != "train" for s in x["claims"]
    }
    for x in rows:
        uid = x["id"]
        flags = set(x["flags"])
        assert len(x["premises"]) + 1 == len(x["claims"]) == len(x["routes"])
        assert x["verdict"] in VALID
        sig = tuple(sorted(normalized_claim(s) for s in x["claims"][:-1]))
        pair = sig, normalized_claim(x["statement"])
        assert pair not in pairs, uid
        pairs.add(pair)
        if sig and sig in seen:
            assert x["split"] == seen[sig][0] == "train", uid
            flags.add("repeat_context")
            x["world"] = seen[sig][1]
        seen[sig] = (x["split"], x["world"])
        if x["split"] == "train" and any(
            normalized_claim(s) in seen_sentences for s in x["claims"]
        ):
            flags.add("shared_heldout_sentence")
        v = native(x["premises"], x["conclusion"])
        x["prediction"] = v
        if v != x["verdict"]:
            flags.add("verdict_disagreement")
        if v == "Inconsistent":
            flags.add("inconsistent")
        x["flags"] = sorted(flags)
        x["eligible"] = not bool(
            flags & (HOLD | {"shared_heldout_sentence", "repeat_context"})
        )
        x["unqualified"] = x["eligible"] and not flags
        x["provenance"] = (
            "reconstructed"
            if x["source"] == ADDED
            else ("revised" if x["changes"] else "original_normalized")
        )
    if certify:
        with ProcessPoolExecutor(max_workers=6) as ex:
            jobs = (
                (x["id"], x["premises"], x["conclusion"], x["prediction"]) for x in rows
            )
            assert list(ex.map(crosscheck, jobs, chunksize=32)) == [
                x["id"] for x in rows
            ]
    return rows


def stats(rows):
    return {
        "rows": len(rows),
        "claims": sum(len(x["claims"]) for x in rows),
        "outcomes": Counter(x["verdict"] for x in rows),
        "answer_agrees": sum(x["verdict"] == x["prediction"] for x in rows),
        "eligible": sum(x["eligible"] for x in rows),
        "unqualified": sum(x["unqualified"] for x in rows),
        "provenance": Counter(x["provenance"] for x in rows),
        "flags": Counter(f for x in rows for f in x["flags"]),
    }


def save(rows, root, certify):
    manifest = {
        "version": "proverqa_expanded_v1",
        "z3": certify,
        "sources": {
            p.name: sha(p)
            for p in [
                provergen.SOURCE,
                *[Path(f"data/pq/{s}.json") for s in ("easy", "medium", "hard")],
            ]
        },
        "hold": sorted(HOLD),
        "files": {},
        "groups": {},
    }
    fields = {
        "prompts": "id world context statement",
        "fol": "id premises conclusion",
        "verdicts": "id verdict",
        "audit": "id source choices prediction flags eligible unqualified provenance notes changes issues",
        "alignment": "id claims routes",
    }
    for split in ("train", "dev", "test"):
        part = [x for x in rows if x["split"] == split]
        manifest["groups"][split] = stats(part)
        for src in (SOURCE, ADDED):
            if subset := ([x for x in part if x["source"] == src]):
                manifest["groups"][split + "_" + src] = stats(subset)
        for name, keys in fields.items():
            file = root / split / (name + ".jsonl")
            write(file, [{k: x[k] for k in keys.split()} for x in part])
            manifest["files"][str(file.relative_to(root))] = sha(file)
        if split == "train":
            clean = root / "eligible_train_ids.json"
            clean.write_text(
                json.dumps([x["id"] for x in part if x["eligible"]], indent=1)
            )
            manifest["files"][clean.name] = sha(clean)
    out = root / "manifest.json"
    tmp = root / "manifest.tmp"
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    tmp.replace(out)
    return manifest


def build(certify):
    rows = audit([*originals(), *new_rows()], certify)
    assert set(edits()).issubset(
        {s for x in rows if x["source"] == ADDED for s in x["claims"]}
    )
    out = save(rows, ROOT if certify else SCRATCH, certify)
    for k, v in out["groups"].items():
        print(k, v["rows"], v["answer_agrees"], v["eligible"], v["unqualified"])
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--certify", action="store_true")
    build(p.parse_args().certify)
