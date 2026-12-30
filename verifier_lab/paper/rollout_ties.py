"""Reproduce the descriptive checks in related_work.md using saved training rollouts.

Run from the project root with python -m paper.rollout_ties after sourcing env.sh.
No model inference. The structure check is a diagnostic, not a fidelity label.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

from supervision.benchmark import SETS, decode, matches, outcome, render, rows


def audit(series, size):
    path = Path(f"runs/{series}/s73/n{size}/sft_grpo/samples.jsonl")
    groups = defaultdict(list)
    with path.open() as file:
        for line in file:
            row = json.loads(line)
            groups[row["step"], row["id"]].append(row)
    ids = {uid for _, uid in groups}
    assert len(ids) == size * len(SETS)

    def labels(field):
        return {
            row["id"]: row
            for ds in SETS
            for row in rows(ds, "train", field)
            if row["id"] in ids
        }

    gold = labels("fol")
    verdict = labels("verdicts")
    counts = defaultdict(Counter)
    for (step, uid), samples in groups.items():
        ds = uid.split(":")[0]
        assert len(samples) == 4
        target = verdict[uid]["verdict"]
        for row in samples:
            assert outcome(ds, row["text"]) == row["prediction"], (series, uid, step)
        hits = [row["prediction"] == target for row in samples]
        tags = ["all_correct" if all(hits) else "mixed" if any(hits) else "all_wrong"]
        if all(hits):
            exact = [matches(row["text"], gold[uid]) for row in samples]
            if any(exact) and not all(exact):
                tags.append("split_on_structure")
        counts[ds].update(tags)
        if (
            series == "curves"
            and size == 256
            and uid in {"proverqa:easy:128:q", "proverqa:easy:88:q"}
        ):
            print(uid, "logged step", step)
            for text in [render(gold[uid])] + [s["text"] for s in samples]:
                assert outcome(ds, text) == target
                print(text, "=>", target)
                if uid == "proverqa:easy:128:q":
                    premises, _ = decode(text)
                    probe = "\n".join(premises + ["⊢ adventurous(Madisyn)"])
                    print("adventurous(Madisyn)", outcome(ds, probe))

    total = sum(counts.values(), Counter())
    assert sum(total[k] for k in ("all_correct", "mixed", "all_wrong")) == len(groups)
    print(series, len(ids), len(groups), "groups", total)
    for ds in SETS:
        print(" ", ds, counts[ds])


if __name__ == "__main__":
    for source in ("flops", "curves"):
        for per_dataset in (64, 256):
            audit(source, per_dataset)
