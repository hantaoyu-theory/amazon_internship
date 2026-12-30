import collections
import glob
import json
import re
from pathlib import Path

import pyarrow.parquet as pq

from .solver import solve


def read(folder, split):
    return pq.read_table(glob.glob(f"data/{folder}/{split}*parquet")[0]).to_pylist()


def pwformula(x):
    ats = []
    for s, v, o, n in re.findall(
        r'\("([^"]+)" "([^"]+)" "([^"]+)" "([+~-])"\)', x["representation"]
    ):
        sub = "x" if s in ("someone", "something") else s.title().replace(" ", "")
        obj = o.title().replace(" ", "")
        ats.append(
            ("¬" if n != "+" else "")
            + (f"{o}({sub})" if v == "is" else f"{v}({sub}, {obj})")
        )
    assert len(ats) == x["representation"].count('("') and ats, x
    if len(ats) == 1:
        return ats[0]
    b = " ∧ ".join(ats[:-1])
    if len(ats) > 2:
        b = "(" + b + ")"
    body = f"{b} → {ats[-1]}"
    return "∀x (" + body + ")" if "(x" in body else body


def pw(split):
    for e in read("pw", split):
        facts = [x for kind in ("triples", "rules") for x in e[kind].values() if x]
        assert " ".join(x["text"] for x in facts) == e["theory"]
        fs = [pwformula(x) for x in facts]
        qs = [
            (k, q["question"], pwformula(q), q["answer"], q["QDep"])
            for k, q in e["questions"].items()
            if q
        ]
        yield e["id"], e["theory"], fs, qs


def pronto(split):
    def sing(x):
        return x[:-2] if x.endswith("uses") else x

    def parse(s):
        m = re.fullmatch(r"(Each |Every )?(\w+) (are|is) (not )?(?:an? )?(\w+)", s)
        if m is None:
            raise ValueError(s)
        a, b, verb, c, d = m.groups()
        pred = ("¬" if c else "") + sing(d)
        if a or verb == "are":
            return f"∀x ({sing(b.lower())}(x) → {pred}(x))"
        return f"{pred}({b})"

    for i, r in enumerate(read("pt", split)):
        s, q = r["question"].split("True or false:")
        t = s.strip().rstrip(".").split(". ")
        q = q.strip()
        yield (
            str(i),
            s.strip(),
            list(map(parse, t)),
            [("q", q, parse(q.rstrip(".")), str(r["answer"]).title(), None)],
        )


def prover(diff):
    for e in json.loads(Path("data/pq/" + diff + ".json").read_text()):
        rest = e["context"]
        fs = []
        while rest:
            k = next(k for k in e["nl2fol"] if rest.startswith(k))
            fs.append(e["nl2fol"][k])
            rest = rest[len(k) :].strip()
        q = e["question"].split("?", 1)[1].strip()
        yield (
            str(e["id"]),
            e["context"],
            fs,
            [
                (
                    "q",
                    q,
                    e["conclusion_fol"],
                    {"A": "True", "B": "False", "C": "Unknown"}[e["answer"]],
                    diff,
                )
            ],
        )


if __name__ == "__main__":
    for ds, sets, fn in [
        ("pq", ["easy", "medium", "hard"], prover),
        ("pw", ["train", "dev", "test"], pw),
        ("pt", ["train", "validation", "test"], pronto),
    ]:
        for sp in sets:
            c = collections.Counter()
            bad = []
            for k, ctx, p, q in fn(sp):
                try:
                    v = solve(p, [x[2] for x in q])
                except Exception as e:
                    print(ds, sp, k, str(e), p[:2], q[0])
                    raise
                for r, ans in zip(q, v):
                    c[(r[3], ans)] += 1
                    if r[3] != ans:
                        bad.append((k, r[0], r[3], ans))
            print(ds, sp, c, "bad:", len(bad), bad[:4], flush=True)
