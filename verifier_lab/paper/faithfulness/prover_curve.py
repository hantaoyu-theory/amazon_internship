"""Score the fixed-budget ProverQA checkpoints and join English judgments by exact text."""

import argparse
from collections import Counter
from pathlib import Path

from supervision import benchmark, binary_reward, naming, solver
from supervision import prover_curve as curve

from . import solo
from .binary import export_csv

checks = solo.checks
ROOT, DS, STEPS = curve.ROOT, curve.DS, curve.STEPS
NOTES = Path(__file__).with_suffix(".tsv")


def score(job, plan, sources, refresh=False):
    n, step = job["n"], job["step"]
    d = curve.folder(n, step)
    meta = curve.read(d / "done.json")
    assert meta["job"] == job and meta["dev"] == plan["dev"]
    assert meta["greedy"] == curve.sha(d / "greedy.jsonl")
    assert meta["losses"] == curve.sha(d / "losses.json")
    assert meta["reused"] == (step == STEPS[n][-1])
    losses = curve.read(d / "losses.json")
    assert losses["job"] == job and losses["dev"] == plan["dev"]
    assert curve.base.ids(losses["rows"]) == list(sources)
    cache = d / "scores.json"
    if cache.is_file() and not refresh:
        output = curve.read(cache)
        assert output["meta"] == meta and output["digest"] == curve.base.digest(
            output["rows"]
        )
        return output["rows"]
    rows = checks.lines(d / "greedy.jsonl")
    assert curve.base.ids(rows) == list(sources)
    results = []
    for i, (r, loss) in enumerate(zip(rows, losses["rows"], strict=True), 1):
        uid = r["id"]
        x = sources[uid]
        text = r["text"]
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
                "step": step,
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
                "ref_tokens": loss["tokens"],
                "nll_sum": loss["nll_sum"],
            }
        )
    curve.save(
        cache, {"meta": meta, "digest": curve.base.digest(results), "rows": results}
    )
    return results


def known():
    prev = solo.old(fixed=True)
    final = {}
    for x in checks.sheet(curve.fixed.ROOT / "translations.csv"):
        if x["dataset"] != DS:
            continue
        k = solo.key(x)
        assert x["reading"] in ("faithful", "qualified", "error")
        assert checks.sha(x["text"].encode()) == x["text_sha256"]
        assert k not in prev or x["reading"] == prev[k]["reading"]
        prev[k] = x
        final[int(x["train_n"]), x["id"]] = x
    assert len(final) == len(STEPS) * curve.fixed.DEV
    # Adjudicate a reused judgment only in this analysis. Earlier files stay frozen.
    key = (
        "proverqa:easy:369:q",
        "137e95d7601ff9f0601948d2460e096f2cc71a4d3bb87cbf8c1f79076acfe8be",
    )
    old = prev[key]
    assert old["text"].splitlines()[:2] == [
        "unconventional(heath)",
        "unconventional(cezar)",
    ]
    assert old["context"].startswith(
        "Cesar is unconventional. Heath is unconventional."
    )
    assert key not in {solo.key(r) for r in final.values()}
    prev[key] = {
        **old,
        "reading": "faithful",
        "reading_note": "Both facts are present in reverse order. The rule, supporting fact and negative query still name Heath. Rechecked for the curve.",
    }
    return prev, final


def check_permutations(rows):
    """Permuting intact premises preserves their contents. Keep repeated claims."""
    grades = {}
    for r in rows:
        if r["prediction"] == "Invalid":
            continue
        ps, q = benchmark.decode(r["text"])
        key = r["id"], tuple(sorted(map(solver.parse, ps))), solver.parse(q)
        assert grades.setdefault(key, r["reading"]) == r["reading"], r["id"]


def summary(j, group):
    tokens = sum(r["ref_tokens"] for r in group)
    avg = sum(r["nll_sum"] for r in group) / tokens
    assert avg == curve.read(curve.folder(j["n"], j["step"]) / "losses.json")["nll"]
    counts = solo.count(group)
    return dict(
        train_n=j["n"],
        step=j["step"],
        steps_pct=j["steps_pct"],
        flops=j["flops"],
        flops_pct=j["flops_pct"],
        stage=j["stage"],
        gold_tokens=tokens,
        nll=avg,
        mean_question_nll=sum(r["nll_sum"] / r["ref_tokens"] for r in group)
        / len(group),
        accuracy=counts["correct"] / len(group),
        faithfulness=counts["faithful"] / len(group) if not counts["unread"] else "",
        **counts,
    )


def report(final=False, refresh=False):
    plan = curve.read(ROOT / "plan.json")
    src = solo.sources(DS)
    assert Counter(k.split(":")[1] for k in src) == {
        "easy": 50,
        "medium": 50,
        "hard": 50,
    }
    assert (
        curve.base.digest(curve.base.source(DS, curve.fixed.DEV, "dev")) == plan["dev"]
    )
    assert (
        curve.base.digest(
            [
                dict(x, reference=checks.fol(src[x["id"]]))
                for x in curve.base.source(DS, curve.fixed.DEV, "dev")
            ]
        )
        == plan["references"]
    )
    if final:
        assert (ROOT / "finished.json").exists()
        assert plan["jobs"] == [j for n in STEPS for j in curve.schedule(n)]
    previous, endpoints = known()
    notes = checks.sheet(NOTES)
    ratings = {solo.key(x): x for x in notes}
    assert len(ratings) == len(notes) and not ratings.keys() & previous.keys()
    assert all(
        x["reading"] in ("error", "qualified", "faithful") and x["reading_note"].strip()
        for x in notes
    )
    groups = {}
    for j in plan["jobs"]:
        key = j["n"], j["step"]
        if (curve.folder(*key) / "done.json").exists():
            groups[key] = score(j, plan, src, refresh)
    if not groups:
        print("No greedy generations finished yet.")
        return
    rows = [r for key in sorted(groups, reverse=True) for r in groups[key]]
    pending = solo.annotate(rows, previous, ratings)
    first = {solo.key(x): x["step"] for x in reversed(rows)}
    for x in pending:
        x["step"] = first[solo.key(x)]
    curve.save(ROOT / "pending.json", pending)
    for x in rows:
        n = x["train_n"]
        if x["step"] == STEPS[n][-1]:
            y = endpoints[n, x["id"]]
            assert all(str(x[field]) == y[field] for field in y if field != "method"), (
                x["id"]
            )
    if final:
        assert not pending and len(groups) == 24 and len(rows) == 3600
        check_permutations(rows)
        assert ratings.keys() == {solo.key(r) for r in rows if r["method"] == "review"}
        assert all(len(group) == curve.fixed.DEV for group in groups.values())
    summaries = []
    for j in plan["jobs"]:
        k = j["n"], j["step"]
        if k in groups:
            summaries.append(summary(j, groups[k]))
    assert len({s["gold_tokens"] for s in summaries}) == 1
    export_csv(ROOT / "summary.csv", summaries)
    export_csv(
        ROOT / "translations.csv", [r for k in sorted(groups) for r in groups[k]]
    )
    print(
        len(groups),
        "checkpoints",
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
            x["step"],
            round(x["nll"], 5),
            x["correct"],
            x["faithful"] if x["faithful"] != "" else "?",
            x["unread"],
        )
    return groups, summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    report(**vars(parser.parse_args()))
