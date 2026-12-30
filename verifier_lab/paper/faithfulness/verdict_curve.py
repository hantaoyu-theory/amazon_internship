"""Score fresh-verdict GRPO continuations and verified SFT baselines on ProverQA dev."""

import argparse
from collections import Counter
from pathlib import Path

from supervision import benchmark, binary_reward, naming
from supervision import verdict_curve as exp

from . import prover_curve as previous
from . import solo
from .binary import export_csv

ROOT, DS, checks = exp.ROOT, exp.DS, solo.checks
NOTES = Path(__file__).with_suffix(".tsv")
curve = exp.curve
REFERENCE = (128, 0)


def known():
    old, _ = previous.known()
    frozen = {}
    for r in checks.sheet(curve.ROOT / "translations.csv"):
        key = solo.key(r)
        assert checks.sha(r["text"].encode()) == key[1]
        assert r["reading"] in ("faithful", "qualified", "error")
        assert key not in old or old[key]["reading"] == r["reading"]
        old[key] = r
        n = int(r["train_n"])
        if int(r["step"]) == curve.STEPS[n][1]:
            frozen[n, r["id"]] = r
    assert len(frozen) == 450
    return old, frozen


def score(n, k, plan, src, refresh):
    d = exp.dest(n, k)
    j = next(x for x in plan["starts"] if x["n"] == n)
    if k:
        path = d / "dev.jsonl"
        meta = exp.read(d / "evaluation.json")
        assert meta == {
            "n": n,
            "k": k,
            "dev_sha256": plan["dev_sha256"],
            "outputs_sha256": exp.sha(path),
            "adapter": exp.sha(d / "grpo" / exp.ADAPTER),
            "active": True,
            "start_sha256": j["adapter"],
        }
        recipe = exp.read(d / "grpo/recipe.json")
        assert recipe["start"] == j and recipe["new_verdicts"] == k
    else:
        original = curve.folder(n, j["step"])
        path = original / "greedy.jsonl"
        meta = exp.read(original / "done.json")
        assert meta["job"] == j and meta["dev"] == plan["dev_sha256"]
        assert meta["greedy"] == exp.sha(path)
    cache = d / "scores.json"
    if cache.is_file() and not refresh:
        out = exp.read(cache)
        assert out["meta"] == meta and exp.digest(out["rows"]) == out["digest"]
        return out["rows"]
    rows = checks.lines(path)
    assert exp.ids(rows) == list(src)
    results = []
    for i, r in enumerate(rows, 1):
        uid, text = r["id"], r["text"]
        x = src[uid]
        pred = benchmark.outcome(DS, text)
        if pred in solo.VALID:
            p, q = benchmark.decode(text)
            assert checks.z3_verify((DS, uid, p, [q], [pred])) == (DS, 1)
        cleaned = naming.clean_text(DS, text)
        ok, reason = binary_reward.check(DS, checks.fol(x), cleaned)
        if reason != "invalid":
            assert checks.independent(DS, x, cleaned) == ok
        results.append(
            {
                "dataset": DS,
                "train_n": n,
                "verdicts": k,
                "sft_step": j["step"],
                "position": i,
                "id": uid,
                "context": x["context"],
                "statement": x["statement"],
                "verdict": x["verdict"],
                "prediction": pred,
                "valid": int(pred in solo.VALID),
                "correct": int(pred == x["verdict"]),
                "equivalent": ok,
                "z3_reason": reason,
                "text_sha256": checks.sha(text.encode()),
                "text": text,
                "tokens": r["tokens"],
            }
        )
    exp.save(cache, {"meta": meta, "digest": exp.digest(results), "rows": results})
    return results


def summary(group, j):
    n, k = group[0]["train_n"], group[0]["verdicts"]
    d = exp.dest(n, k) / "grpo"
    recipe = exp.read(d / "recipe.json") if k else {}
    mixed = (
        sum(r["variable_groups"] for r in checks.lines(d / "train.jsonl")) if k else 0
    )
    counts = solo.count(group)
    return dict(
        train_n=n,
        verdicts=k,
        sft_step=j["step"],
        sft_flops=j["flops"],
        grpo_flops=recipe.get("stage_flops", 0),
        batches=recipe.get("steps", 0),
        updates=recipe.get("updates", 0),
        mixed=mixed,
        accuracy=counts["correct"] / len(group),
        faithfulness=counts["faithful"] / len(group) if not counts["unread"] else "",
        **counts,
    )


def report(final=False, refresh=False):
    plan = exp.read(ROOT / "design.json")
    src = solo.sources(DS)
    assert list(src) == plan["dev_ids"] and Counter(k.split(":")[1] for k in src) == {
        "easy": 50,
        "medium": 50,
        "hard": 50,
    }
    assert (
        exp.digest([dict(x, reference=checks.fol(src[x["id"]])) for x in exp.dev()])
        == exp.read(curve.ROOT / "plan.json")["references"]
    )
    if final:
        assert exp.preflight() == plan
        assert exp.read(ROOT / "finished.json") == {
            "jobs": plan["jobs"],
            "design_sha256": exp.sha(ROOT / "design.json"),
        }
    old, frozen = known()
    notes = checks.sheet(NOTES)
    ratings = {solo.key(r): r for r in notes}
    assert len(ratings) == len(notes) and not ratings.keys() & old.keys()
    assert all(
        x["reading"] in ("error", "qualified", "faithful") and x["reading_note"].strip()
        for x in notes
    )
    starts = {j["n"]: j for j in plan["starts"]}
    jobs = [(n, 0) for n in starts] + [
        (n, k) for n, k in plan["jobs"] if (exp.dest(n, k) / "evaluation.json").exists()
    ]
    groups = {(n, k): score(n, k, plan, src, refresh) for n, k in jobs}
    rows = [x for group in groups.values() for x in group]
    pending = solo.annotate(rows, old, ratings)
    first = {solo.key(x): x["verdicts"] for x in reversed(rows)}
    for x in pending:
        x["step"] = first[solo.key(x)]
    exp.save(ROOT / "pending.json", pending)
    for n in starts:
        for r in groups[n, 0]:
            ref = frozen[n, r["id"]]
            assert all(
                str(r[field]) == ref[field]
                for field in r
                if field in ref and field != "method"
            ), r["id"]
    if final:
        assert not pending and len(groups) == len(starts) + len(plan["jobs"])
        assert len(rows) == len(groups) * 150
        previous.check_permutations(rows)
        assert ratings.keys() == {solo.key(x) for x in rows if x["method"] == "review"}
    summaries = [summary(groups[n, k], starts[n]) for n, k in sorted(groups)]
    export_csv(ROOT / "summary.csv", summaries)
    export_csv(
        ROOT / "translations.csv", [r for key in sorted(groups) for r in groups[key]]
    )
    print(
        len(groups),
        "policies",
        len(rows),
        "outputs",
        len({solo.key(x) for x in rows}),
        "unique",
        len(notes),
        "new readings",
        len(pending),
        "pending",
    )
    print(Counter((x["train_n"], x["step"]) for x in pending))
    for x in summaries:
        print(
            x["train_n"],
            x["verdicts"],
            x["correct"],
            x["faithful"] if x["faithful"] != "" else "?",
            x["unread"],
            x["mixed"],
            x["updates"],
        )
    return groups, summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    report(**vars(parser.parse_args()))
