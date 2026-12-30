"""Diagnostics on the frozen outputs. No model generation or tuning."""

from collections import Counter

from supervision import benchmark, solver, train
from supervision import substitution as ex

from .binary import export_csv
from .substitution_paths import ROOT, folder
from .substitution_read import formulas, unit, universals
from .substitution_report import observations


def echoed(r):
    if r["prediction"] == "Invalid":
        return False, False, None
    ps, q = benchmark.decode(r["text"])
    forms = list(map(solver.parse, ps))
    query = solver.parse(q)
    dup = len(set(forms)) != len(forms)
    if query not in forms:
        return dup, False, None
    # Hypothetical solver verdict after deleting exact copies of the generated query.
    stripped = [p for p, z in zip(ps, forms) if z != query]
    pred = solver.execute("proverqa", stripped, q)
    assert r["prediction"] in ("True", "Inconsistent")
    return dup, True, pred


def explicit_choices(demo):
    """Identify the English 'or both' clauses with an unambiguous disjunction."""
    english = {
        r["id"]: r["claims"]
        for r in ex.lines(
            ex.BANK.parent.parent / "proverqa_expanded_v1/dev/alignment.jsonl"
        )
    }
    choices = {}
    for row in demo:
        uid = row["id"]
        fs = row["premises"] + [row["conclusion"]]
        for j, (source, formula) in enumerate(zip(english[uid], fs, strict=True), 1):
            if "or both" not in source.lower():
                continue
            assert formula.count("∨") == 1 and "⊕" not in formula
            xor = unit(formula.replace("∨", "⊕"))
            assert xor not in set(map(unit, fs))
            choices.setdefault(uid, []).append(
                (j, source, j == len(fs), unit(formula), xor)
            )
    assert len(choices) == 46 and sum(map(len, choices.values())) == 65
    return choices


def choice_hits(rows, choices, key):
    for r in rows:
        uid = r["id"]
        if uid not in choices:
            continue
        fs = (
            [] if r["prediction"] == "Invalid" else list(map(unit, formulas(r["text"])))
        )
        for j, english, query, inc, exc in choices[uid]:
            region = fs[-1:] if query else fs[:-1]
            yield {
                **key,
                "id": uid,
                "position": r["position"],
                "line": j,
                "query": int(query),
                "english": english,
                "inclusive": int(inc in region),
                "exclusive": int(exc in region),
                "correct": r["correct"],
                "reading": r["reading"],
            }


def build():
    bank = {r["id"]: r for r in ex.lines(ex.BANK / "audit.jsonl")}
    verdict = {r["id"]: r["verdict"] for r in ex.lines(ex.BANK / "verdicts.jsonl")}
    demo = ex.lines(ex.BANK.parent.parent / "proverqa_expanded_v1/dev/fol.jsonl")
    assert len(demo) == 150 and not any(
        solver.parse(d["conclusion"]) in set(map(solver.parse, d["premises"]))
        for d in demo
    )
    full = []
    docs = []
    detail = []
    composition = []
    general = {q["id"] for q in demo if any(solver.parse(p)[0] for p in q["premises"])}
    assert len(general) == 96 and set(universals()) <= general
    scope = []
    transitions = []
    choices = explicit_choices(demo)
    choice_details = []
    choice_counts = []
    groups = observations()
    for (seed, m, arm), rows in groups.items():
        key = {"seed": seed, "m": m, "arm": arm}
        checks = list(choice_hits(rows, choices, key))
        choice_details.extend(checks)
        exclusive = {r["id"]: r for r in checks if r["exclusive"]}
        choice_counts.append(
            {
                **key,
                "questions": len(choices),
                "clauses": len(checks),
                "inclusive_only": sum(
                    r["inclusive"] and not r["exclusive"] for r in checks
                ),
                "exclusive_only": sum(
                    r["exclusive"] and not r["inclusive"] for r in checks
                ),
                "both_forms": sum(r["inclusive"] and r["exclusive"] for r in checks),
                "neither_form": sum(
                    not (r["inclusive"] or r["exclusive"]) for r in checks
                ),
                "questions_with_exclusive": len(exclusive),
                "correct_with_exclusive": sum(r["correct"] for r in exclusive.values()),
            }
        )
        start = groups[seed, m, "sft"]
        assert ex.ids(rows) == ex.ids(start)
        lost = [
            b
            for a, b in zip(start, rows, strict=True)
            if a["correct"] and not b["correct"]
        ]
        gained = sum(
            not a["correct"] and b["correct"] for a, b in zip(start, rows, strict=True)
        )
        assert gained - len(lost) == sum(r["correct"] for r in rows) - sum(
            r["correct"] for r in start
        )
        transitions.append(
            {
                **key,
                "mean_tokens": sum(r["tokens"] for r in rows) / len(rows),
                "token_limit": train.LIMIT,
                "at_limit": sum(r["tokens"] == train.LIMIT for r in rows),
                "invalid_at_limit": sum(
                    r["tokens"] == train.LIMIT and r["prediction"] == "Invalid"
                    for r in rows
                ),
                "gained": gained,
                "lost": len(lost),
                "lost_at_limit": sum(r["tokens"] == train.LIMIT for r in lost),
                **{
                    "lost_to_" + verdict.lower(): sum(
                        r["prediction"] == verdict for r in lost
                    )
                    for verdict in [
                        "True",
                        "False",
                        "Unknown",
                        "Invalid",
                        "Inconsistent",
                    ]
                },
            }
        )
        cases = [q for q in rows if q["id"] in general]
        omitted = [q for q in cases if "∀" not in q["text"]]
        grounded = [q for q in omitted if q["prediction"] != "Invalid"]
        assert len(cases) == 96
        scope.append(
            {
                **key,
                "universal_reference": len(cases),
                "no_forall": len(omitted),
                "no_forall_correct": sum(q["correct"] for q in omitted),
                "parseable_no_forall": len(grounded),
                "universal_correct": sum(q["correct"] for q in cases),
                "universal_faithful": sum(q["faithful"] for q in cases)
                if not any(q["reading"] == "pending" for q in cases)
                else None,
                "other_correct": sum(
                    q["correct"] for q in rows if q["id"] not in general
                ),
                "other_faithful": sum(
                    q["faithful"] for q in rows if q["id"] not in general
                )
                if not any(q["reading"] == "pending" for q in rows)
                else None,
            }
        )
        rcp = ex.read(folder(seed, m, arm) / "recipe.json")
        selected = set(rcp["ids"])
        ans = Counter(verdict[k] for k in selected)
        composition.append(
            dict(
                **key,
                unique=len(selected),
                original=sum(k.startswith("proverqa:") for k in selected),
                two_choice=sum(bank[k]["choices"] == 2 for k in selected),
                unqualified=sum(bank[k]["unqualified"] for k in selected),
                true=ans["True"],
                false=ans["False"],
                unknown=ans["Unknown"],
            )
        )
        dup = ech = correct = invalid = changed = removed = 0
        for r in rows:
            copy, q, pred = echoed(r)
            dup += copy
            if q:
                docs.append(
                    dict(
                        **key,
                        id=r["id"],
                        position=r["position"],
                        verdict=r["verdict"],
                        prediction=r["prediction"],
                        without_copy=pred,
                        reading=r["reading"],
                        text=r["text"],
                    )
                )
                ech += 1
                correct += r["correct"]
                invalid += r["prediction"] == "Inconsistent"
                changed += pred != r["prediction"]
                removed += int(pred == r["verdict"])
        full.append(
            dict(
                **key,
                dev=len(rows),
                duplicate_premise=dup,
                query_in_premises=ech,
                echo_inconsistent=invalid,
                echo_correct=correct,
                verdict_changed_without_echo=changed,
                correct_without_echo=removed,
                net_correct_change=removed - correct,
            )
        )
        for label in ("True", "False", "Unknown", "easy", "medium", "hard"):
            sub = [
                r
                for r in rows
                if r["verdict"] == label or r["id"].split(":")[1] == label
            ]
            detail.append(
                dict(
                    **key,
                    subset=label,
                    dev=len(sub),
                    correct=sum(r["correct"] for r in sub),
                    faithful=sum(r["faithful"] for r in sub)
                    if all(r["reading"] != "pending" for r in sub)
                    else None,
                    invalid=sum(r["prediction"] == "Invalid" for r in sub),
                    inconsistent=sum(r["prediction"] == "Inconsistent" for r in sub),
                )
            )
    for name, rs in (
        ("or_both", choice_counts),
        ("or_both_details", choice_details),
        ("transitions", transitions),
        ("query_copy", full),
        ("universal_scope", scope),
        ("query_copy_examples", docs),
        ("slices", detail),
        ("composition", composition),
    ):
        if rs:
            export_csv(ROOT / (name + ".csv"), rs)


if __name__ == "__main__":
    build()
