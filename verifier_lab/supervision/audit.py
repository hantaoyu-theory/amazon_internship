"""Independent Z3 check using the archive parser, ground-level signed forward rules for PW."""

import collections
import concurrent.futures
import hashlib
import itertools
import json
import operator
import re
import sys
from pathlib import Path

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "archive/opsd_autoformal/core")
)
import z3
from fol_to_smt import P, _tokenize

from .labels import OUT


def parse(f):
    # The archive tokenizer splits '<->' a second time at '->', discarding
    # the '<'. Keep biconditionals intact for the archive parser's iff rule.
    tokens = []
    for i, part in enumerate(re.split("↔|⇔|<->", f)):
        if i:
            tokens.append("<->")
        tokens.extend(_tokenize(part))
    p = P(tokens)
    a = p.parse()
    assert p.peek() is None
    return a


def z3_verify(item):
    dataset, world, ps, queries, ys = item
    signed = dataset.startswith("proofwriter")
    forms = list(map(parse, ps + queries))
    constants = set()

    def collect(a, bound=None):
        if a[0] == "app":
            constants.update(t[1] for t in a[2] if t[1] != bound)
        elif a[0] == "forall":
            assert bound is None and a[1] in ("x", "y", "z")
            collect(a[2], a[1])
        else:
            for b in a[1:]:
                collect(b, bound)

    for f in forms:
        collect(f)

    def encode(a, binding=None, negative=False):
        op = a[0]
        if op == "app":
            return z3.Bool(
                ("minus_" if negative else "plus_")
                + a[1]
                + "@"
                + ",".join((binding or {}).get(t[1], t[1]) for t in a[2])
            )
        if op == "not":
            if signed:
                return encode(a[1], binding, not negative)
            return z3.Not(encode(a[1], binding))
        if op == "forall":
            return z3.And(*[encode(a[2], {a[1]: v}) for v in constants])
        return {
            "and": z3.And,
            "or": z3.Or,
            "xor": z3.Xor,
            "->": z3.Implies,
            "<->": operator.eq,
        }[op](encode(a[1], binding), encode(a[2], binding))

    sol = z3.Solver()
    sol.add(*[encode(a) for a in forms[: len(ps)]])
    assert sol.check() == z3.sat, world
    for f, y in zip(forms[len(ps) :], ys, strict=True):
        q = encode(f)
        opposite = encode(f, negative=True) if signed else z3.Not(q)
        pos = sol.check(z3.Not(q))
        neg = sol.check(z3.Not(opposite))
        assert z3.unknown not in [pos, neg] and not (pos == neg == z3.unsat)
        ans = "True" if pos == z3.unsat else "False" if neg == z3.unsat else "Unknown"
        assert ans == y, (world, ans, y)
    return dataset, len(ys)


def jobs(splits):
    for split in sorted(splits):
        d = OUT / split

        def read(name, d=d):
            with open(d / (name + ".jsonl")) as f:
                for l in f:
                    yield json.loads(l)

        streams = zip(read("prompts"), read("fol"), read("verdicts"), strict=True)
        for world, group in itertools.groupby(streams, key=lambda row: row[0]["world"]):
            items = list(group)
            assert all(
                x["id"] == y["id"] == z["id"]
                and items[0][1]["premises"] == y["premises"]
                for x, y, z in items
            )
            yield (
                d.parent.name,
                world,
                items[0][1]["premises"],
                [y["conclusion"] for x, y, z in items],
                [z["verdict"] for x, y, z in items],
            )


if __name__ == "__main__":
    manifest = json.loads((OUT / "manifest.json").read_text())
    for file, sha in manifest["sha256"].items():
        assert hashlib.sha256((OUT / file).read_bytes()).hexdigest() == sha
    counts = collections.Counter()
    with concurrent.futures.ProcessPoolExecutor(12) as pool:
        for ds, n in pool.map(z3_verify, jobs(manifest["stats"]), chunksize=32):
            counts[ds] += n
    assert sum(counts.values()) == manifest["questions"]
    result = {
        "z3": z3.get_version_string(),
        "verified": dict(counts),
        "total": sum(counts.values()),
    }
    Path("supervision/audit.json").write_text(json.dumps(result, indent=2))
    print(result)
