"""Read the frozen logs and regenerated texts without using the comparison report code."""

import argparse
import csv
import hashlib
import json
import math
import operator
from collections import Counter
from functools import lru_cache
from pathlib import Path

import z3

from supervision import benchmark, binary_reward, fidelity, naming
from supervision.audit import parse as archive_parse
from supervision.audit import z3_verify

ROOT = Path("runs/clean192/s73")
DEST = ROOT / "verification"
BANK = Path("data/supervision_baseverb_v2")
HERE = Path(__file__).parent
ARMS = {"continued_sft": "Continued SFT", "binary_grpo": "SFT + GRPO"}
SETS = ("proverqa", "proofwriter", "prontoqa")
NOTE = HERE / "verification.tsv"


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def save(name, item):
    (DEST / name).write_text(json.dumps(item, indent=2, ensure_ascii=False) + "\n")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sheet(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(
            csv.DictReader(stream, delimiter="\t" if path.suffix == ".tsv" else ",")
        )


def index(rows, ids):
    found = {r["id"]: r for r in rows}
    assert len(found) == len(rows) == len(ids) and found.keys() == set(ids)
    return found


def source(split):
    design = read(ROOT / "design.json")
    ids = design["dev_ids"] if split == "dev" else design["training"]["ids"]
    selected = set(ids)
    assert len(selected) == len(ids) == (96 if split == "dev" else 192)
    out = {k: {} for k in ids}
    for key in ["prompts", "fol"] + (["verdicts"] if split == "dev" else []):
        records = []
        for ds in SETS:
            with (BANK / ds / split / (key + ".jsonl")).open() as f:
                records.extend(x for x in map(json.loads, f) if x["id"] in selected)
        for k, x in index(records, ids).items():
            out[k].update(x)
    return out


def fol(s):
    return "\n".join(s["premises"] + ["⊢ " + s["conclusion"]])


# Independent check of aligned formulas via the archive parser and finite grounding.
# For the universal one-variable fragment here a countermodel needs at most all
# named entities and one failing witness. A substructure preserves universal truth.
@lru_cache(maxsize=8000)
def line_equal(a, b, signed):
    if a == b:
        return True
    p, q = archive_parse(a), archive_parse(b)
    names = {"$witness"}

    def scan(x, bound=None):
        if x[0] == "app":
            names.update(t[1] for t in x[2] if t[1] != bound)
        elif x[0] == "forall":
            assert bound is None and x[1] in ("x", "y", "z")
            scan(x[2], x[1])
        else:
            for child in x[1:]:
                scan(child, bound)

    scan(p)
    scan(q)

    def term(x, binding=None, neg=False):
        op = x[0]
        if op == "app":
            args = tuple((binding or {}).get(t[1], t[1]) for t in x[2])
            return z3.Bool(str((neg, x[1], args)))
        if op == "forall":
            return z3.And([term(x[2], {x[1]: c}) for c in sorted(names)])
        if op == "not":
            return term(x[1], binding, True) if signed else z3.Not(term(x[1], binding))
        return {
            "->": z3.Implies,
            "<->": operator.eq,
            "and": z3.And,
            "or": z3.Or,
            "xor": z3.Xor,
        }[op](term(x[1], binding), term(x[2], binding))

    solver = z3.Solver()
    solver.add(term(p) != term(q))
    return solver.check() == z3.unsat


def independent(ds, s, cleaned):
    pre, q = benchmark.decode(cleaned)
    if len(pre) != len(s["premises"]):
        return 0
    return int(
        all(
            line_equal(a, b, ds == "proofwriter")
            for a, b in zip([*pre, q], [*s["premises"], s["conclusion"]], strict=True)
        )
    )


def training():
    bank = source("train")
    dev = source("dev")
    for key in ["id", "world", "context"]:
        assert {r[key] for r in bank.values()}.isdisjoint(
            {r[key] for r in dev.values()}
        )
    initial = ROOT / "initial"
    prefix = sha((initial / "adapter_model.safetensors").read_bytes())
    info = {}
    refhash = sha(
        json.dumps({k: fol(s) for k, s in bank.items()}, sort_keys=True).encode()
    )
    samples = lines(ROOT / "binary_grpo/samples.jsonl")
    cursor = 0
    mixed = Counter()
    groups = Counter()
    outcomes = Counter()
    # Recompute the declared linear-layer FLOP proxy from token counts.
    block = 1409286144
    head = 151936 * 2048
    adapter = 17432576

    def forward(n, t):
        return 2 * ((block + adapter) * n + head * t)

    def backward(n, t):
        return (4 * block + 6 * adapter) * n + 4 * head * t

    for name in ["initial", *ARMS]:
        path = ROOT / name
        meta = read(path / "recipe.json")
        expected = read(path / "audit.json")
        log = lines(path / "train.jsonl")
        assert (
            meta["mode"]
            == {"initial": "warm", "continued_sft": "sft", "binary_grpo": "grpo"}[name]
        )
        assert meta["teacher"] is None and meta["experiment"]["verdicts_used"] == 0
        assert meta["experiment"]["reference_sha256"] == refhash
        assert meta["ids"] == list(bank) and meta["seed"] == 73
        assert len(log) == meta["steps"]
        seen = []
        changes = []
        stages = []
        updates = cost = 0
        if name != "initial":
            assert (
                meta["ad"] == str(initial)
                and meta["experiment"]["prefix_sha256"] == prefix
            )
        for i, b in enumerate(log, 1):
            assert i == b["step"]
            n, t = b["input_tokens"] + b["tokens"] - b["prompts"], b["tokens"]
            if name != "initial":
                seen.extend(b["ids"])
                chk = sha(
                    (path / f"step{i:04d}" / "adapter_model.safetensors").read_bytes()
                )
                changed = not stages or stages[-1] != chk
                assert changed == bool(b["updates"])
                if changed:
                    changes.append(i)
                stages.append(chk)
            if name == "binary_grpo":
                mn = mt = g = hits = pn = rn = 0
                for k in b["ids"]:
                    part = samples[cursor : cursor + 4]
                    cursor += 4
                    assert len(part) == 4
                    ds = k.split(":")[0]
                    score = 0
                    for x in part:
                        assert x["id"] == k and x["step"] == i - 1
                        text = naming.clean_text(ds, x["text"])
                        reward, reason = binary_reward.check(ds, fol(bank[k]), text)
                        assert (reward, reason) == (x["reward"], x["reason"])
                        if reason != "invalid":
                            assert independent(ds, bank[k], text) == reward
                        outcomes[reason] += 1
                        score += reward
                        pn += x["prompt_tokens"]
                        rn += x["response_tokens"]
                    groups[score] += 1
                    hits += score
                    if 0 < score < 4:
                        g += 1
                        mixed[k] += 1
                        for x in part:
                            mn += x["prompt_tokens"] + x["response_tokens"] - 1
                            mt += x["response_tokens"]
                assert (pn, rn, g, mn, mt, hits) == tuple(
                    b[k]
                    for k in (
                        "input_tokens",
                        "tokens",
                        "variable_groups",
                        "mixed_positions",
                        "mixed_responses",
                        "reward_sum",
                    )
                )
                assert b["updates"] == (2 if g else 0)
                cost += forward(n, t) + forward(mn, mt) + 2 * backward(mn, mt)
            else:
                assert b["updates"] == 1
                cost += backward(n, t)
            if b["updates"]:
                assert math.isfinite(b["grad"]) and b["grad"] > 0
            if name != "initial":
                assert cost == b["cumulative_stage_flops"]
            updates += b["updates"]
        final = sha((path / "adapter_model.safetensors").read_bytes())
        assert expected["adapter_sha256"] == final
        if name != "initial":
            assert stages[-1] == final and set(seen) == set(bank)
            cost += info["initial"]["flops"]
        assert expected["flops"] == cost
        info[name] = {
            "flops": cost,
            "sha256": final,
            "updates": updates,
            "batches": len(log),
            "changed_batches": changes if name != "initial" else None,
        }
    assert cursor == len(samples)
    assert len({x["sha256"] for x in info.values()}) == 3
    info["rollouts"] = {
        "count": cursor,
        "rewards": dict(outcomes),
        "groups_by_number_of_passes": dict(groups),
        "mixed": sum(mixed.values()),
        "unique_mixed": len(mixed),
    }
    save("training.json", info)
    print("Verified", info["rollouts"])


def identity(k, text):
    return k, sha(text.encode())


def notes(bank):
    """Trace ratings directly to TSVs, verifying every transferred name mapping."""
    labels = {}
    old_texts = {}
    for size in (192, 768):
        for recipe in ("sft", "sft_grpo", "sft_opd"):
            path = Path("runs/flops/s73") / f"n{size // 3}" / recipe / "dev.jsonl"
            for k, row in index(lines(path), bank).items():
                old_texts[identity(k, row["text"])] = row["text"]
                if recipe == "sft":
                    old_texts[k, str(size)] = row["text"]
    for path in [
        "runs/binary_grpo/s73/n64/grpo/dev.jsonl",
        "runs/regimes/schema/s73/n64/sft/dev.jsonl",
    ]:
        for x in lines(Path(path)):
            old_texts[identity(x["id"], x["text"])] = x["text"]
    for path in [
        HERE / "direct.tsv",
        HERE / "hybrid.tsv",
        HERE / "binary.tsv",
        HERE / "clean.tsv",
        NOTE,
    ]:
        for row in sheet(path):
            k = row["id"]
            key = (
                identity(k, old_texts[k, row["training"]])
                if "training" in row
                else (k, row["text_sha256"])
            )
            rate = {c: row[c] for c in ("reading", "query_reading", "reading_note")}
            assert (
                rate["reading"] in ("faithful", "error", "qualified")
                and rate["reading_note"].strip()
            )
            assert labels.setdefault(key, rate) == rate
    for change in read(ROOT / "name_changes.json"):
        k = change["id"]
        old = k, change["prior_sha256"]
        old_text = old_texts[old]
        table = change["rename"]
        new_text = naming.rename(old_text, table)
        inverse = {v: u for u, v in table.items()}
        assert (
            len(inverse) == len(table) and naming.rename(new_text, inverse) == old_text
        )
        ds = k.split(":")[0]
        assert naming.clean_text(ds, old_text) == naming.clean_text(ds, new_text)
        key = identity(k, new_text)
        assert key == (k, change["text_sha256"]) and key not in labels
        labels[key] = labels[old]
    return labels


def replay(bank, partial=False):
    candidates = {}
    for name in ["initial"] + [
        arm + "_" + mode for mode in ("merged", "active") for arm in ARMS
    ]:
        path = DEST / (name + ".jsonl")
        if partial and not path.exists():
            continue
        candidates[name] = index(lines(path), bank)
    return candidates


def pending():
    bank = source("dev")
    known = notes(bank)
    fresh = {}
    for r in replay(bank, True).values():
        for k, row in r.items():
            key = identity(k, row["text"])
            if key not in known:
                fresh[key] = {
                    "id": k,
                    "text_sha256": key[1],
                    "text": row["text"],
                    "context": bank[k]["context"],
                    "statement": bank[k]["statement"],
                }
    save("pending.json", [fresh[k] for k in sorted(fresh)])
    print("Unreviewed", len(fresh), Counter(k[0].split(":")[0] for k in fresh))


def score(k, row, s, labels):
    ds = k.split(":")[0]
    text = row["text"]
    pred = benchmark.outcome(ds, text)
    if pred in ("True", "False", "Unknown"):
        ps, q = benchmark.decode(text)
        # The second parser uses independent grounding and Z3, including signed ProofWriter.
        assert z3_verify((ds, k, ps, [q], [pred])) == (ds, 1)
    norm = naming.clean_text(ds, text)
    r, reason = binary_reward.check(ds, fol(s), norm)
    if reason != "invalid":
        assert independent(ds, s, norm) == r
    uid = identity(k, text)
    note = labels[uid]
    return dict(
        id=k,
        dataset=ds,
        context=s["context"],
        statement=s["statement"],
        verdict=s["verdict"],
        prediction=pred,
        correct=s["verdict"] == pred,
        faithful=note["reading"] == "faithful",
        equivalent=r,
        structural=fidelity.matches(text, s),
        z3_reason=reason,
        text=text,
        text_sha256=uid[1],
        tokens=row["tokens"],
        cleaned_output=norm,
        cleaned_reference=fol(s),
        **note,
    )


def summarize(rows):
    return {
        ds: {
            key: sum(
                int(v[key]) for v in rows.values() if v["dataset"] == ds or ds == "all"
            )
            for key in ["correct", "faithful", "equivalent", "structural"]
        }
        for ds in (*SETS, "all")
    }


def diff(a, b):
    changes = {}
    for f in [
        "text",
        "prediction",
        "correct",
        "faithful",
        "equivalent",
        "structural",
        "reading",
    ]:
        changed = [k for k in a if a[k][f] != b[k][f]]
        if f in ("text", "prediction", "reading"):
            changes[f] = changed
        else:
            changes[f] = {
                "gained": [k for k in changed if b[k][f]],
                "lost": [k for k in changed if a[k][f]],
            }
    return changes


def report():
    bank = source("dev")
    labels = notes(bank)
    rows = replay(bank)
    weights = read(DEST / "weights.json")
    trace = read(DEST / "training.json")
    for arm in ("initial", *ARMS):
        assert (
            weights[arm]["sha256"]
            == trace[arm]["sha256"]
            == sha((ROOT / arm / "adapter_model.safetensors").read_bytes())
        )
    originals = sheet(ROOT / "translations.csv")
    previous = sheet(ROOT / "summary.csv")
    assert len(originals) == 192 and len(previous) == 8
    scores = {}
    for k, s in bank.items():
        assert (
            z3_verify(
                (k.split(":")[0], k, s["premises"], [s["conclusion"]], [s["verdict"]])
            )[1]
            == 1
        )
    for name, items in rows.items():
        assert (
            sha((DEST / (name + ".jsonl")).read_bytes())
            == weights["output_sha256"][name]
        )
        scores[name] = {k: score(k, row, bank[k], labels) for k, row in items.items()}
    totals = {n: summarize(values) for n, values in scores.items()}
    for arm, tag in ARMS.items():
        name = arm + "_merged"
        src = index(lines(ROOT / arm / "dev.jsonl"), bank)
        seen = index([r for r in originals if r["method"] == tag], bank)
        structures = read(ROOT / arm / "dev.structure.json")
        for k, out in scores[name].items():
            assert (
                src[k]["text"],
                src[k]["tokens"],
                src[k]["y"],
                src[k]["prediction"],
            ) == (out["text"], out["tokens"], out["verdict"], out["prediction"])
            assert structures[k] == out["structural"]
            for key in (
                "context",
                "statement",
                "text",
                "text_sha256",
                "correct",
                "verdict",
                "prediction",
                "reading",
                "reading_note",
                "query_reading",
                "faithful",
                "equivalent",
                "z3_reason",
                "cleaned_reference",
                "cleaned_output",
            ):
                assert seen[k][key] == str(out[key]), (k, key)
        for r in previous:
            if tag != r["method"]:
                continue
            assert all(
                int(r[m]) == totals[name][r["dataset"]][m]
                for m in ("correct", "faithful", "equivalent")
            )
    pairs = [
        ("continued_sft_" + mode, "binary_grpo_" + mode)
        for mode in ("merged", "active")
    ]
    pairs += [(arm + "_merged", arm + "_active") for arm in ARMS]
    pairs += [("initial", n) for n in scores if n != "initial"]
    pairs = {a + " to " + b: diff(scores[a], scores[b]) for a, b in pairs}
    save("counts.json", {"totals": totals, "changes": pairs})
    # Rendering is shared. Counts, reference checks and review joins above
    # are independent of those in the original report.
    from .clean import reader

    live = {
        tag: {
            k: dict(x, method=tag, review="verified")
            for k, x in scores[arm + "_active"].items()
        }
        for arm, tag in ARMS.items()
    }
    reader(live, DEST / "review.html", evaluation="Final LoRA adapters active")
    with (DEST / "translations.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        out = csv.DictWriter(
            stream, fieldnames=["evaluation", *next(iter(scores["initial"].values()))]
        )
        out.writeheader()
        for k in sorted(bank):
            for name, values in scores.items():
                out.writerow(dict(evaluation=name, **values[k]))
    print({n: v["all"] for n, v in totals.items()})
    for label, x in pairs.items():
        print(
            label,
            len(x["text"]),
            {k: v for k, v in x.items() if k not in ("text", "reading", "structural")},
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["training", "pending", "report"])
    args = p.parse_args()
    {"training": training, "pending": pending, "report": report}[args.action]()
