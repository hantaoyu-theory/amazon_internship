"""Write the offline reader and the two development-only CSVs."""

import csv
import json
import re

from supervision.benchmark import render

from .check import ROOT, RUN, run

DEST = RUN / "audit"


def write_csv(name, records):
    with (DEST / name).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def main():
    sources, review, follow = run()
    DEST.mkdir(parents=True, exist_ok=True)
    items = []
    for x in review:
        src = sources[x["id"]]
        english = re.split(r"(?<!Dr\.)(?<=\.) ", src["context"])
        assert len(english) == len(src["ref"]["premises"])
        items.append(
            dict(
                **x,
                english=english + [src["statement"]],
                reference=render(src["ref"]),
                probes=[
                    r
                    for r in follow
                    if r["original"] == x["id"]
                    and r["training"] == x["training"]
                    and r["prediction"] != r["gold"]
                ],
            )
        )
    write_csv(
        "translations.csv",
        [
            {
                k: json.dumps(v, ensure_ascii=False)
                if isinstance(v, list | dict)
                else v
                for k, v in r.items()
            }
            for r in items
        ],
    )
    write_csv("proofwriter_replay.csv", follow)
    template = (ROOT / "reader.html").read_text()
    data = json.dumps(items, ensure_ascii=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    (DEST / "index.html").write_text(template.replace("/*RECORDS*/[]", data))
    print(DEST)


if __name__ == "__main__":
    main()
