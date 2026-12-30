"""Sentence-level review of the original 1,500 ProverQA reference documents.

Run python -m supervision.proverqa_recheck from verifier_lab. Read-only. IDs in
the review ledger use difficulty initial + raw integer ID + zero-based premise
index or q. One sentence in, one formula out. No source answer selects a repair.
The source verdict is used only for validation after the translation is fixed.
"""

import collections
import json
import re
from pathlib import Path

from . import naming, solver

BASE = Path("data/supervision_baseverb_v2/proverqa")
SPLITS = {"train": 1050, "dev": 150, "test": 300}
ATOM = re.compile(r"(\w+)\((\w+)\)")

# The reverse definitions are used only for the actual complement readings in
# this bank. E.g. found_not_guilty, non_profit and never_sting retain their sense.
NEGATIVE = {
    "have_no_green_thumb": "have_green_thumb",
    "cannot_be_captured": "can_be_captured",
    "unable_to_sing": "able_to_sing",
    "have_no_distinctive_marking": "have_distinctive_marking",
    "have_no_formal_education": "have_formal_education",
    "did_not_survive_war": "survived_war",
    "have_never_experienced_heartbreak": "have_experienced_heartbreak",
    "hold_no_historical_significance": "hold_historical_significance",
    "have_no_military_experience": "have_military_experience",
    "have_not_found_their_artistic_voice": "have_found_their_artistic_voice",
    "have_no_fixed_address": "have_fixed_address",
}


def polarity(m):
    p, c = m.groups()
    positive = NEGATIVE.get(p)
    if p.startswith(("do_not_", "not_", "non_")):
        positive = re.sub(r"^(do_not_|not_|non_)", "", p)
    return f"¬{positive}({c})" if positive else m[0]


# Reviewed cases without an overt 'and' in the if-clause, or without 'then'.
SHIFT = {
    "e159.1",
    "m464.11",
    "h288.17",
    "h33.14",
    "h65.7",
    "h211.1",
    "m286.12",
    "m173.9",
    "m143.3",
    "h358.13",
}
# Strict incompatibility only. In h31.19 and h254.6 the first clause suffices.
INCOMPATIBLE = {
    "m411.6",
    "m467.0",
    "m467.1",
    "h468.10",
    "h31.19",
    "h418.6",
    "h1.1",
    "h1.17",
    "m362.0",
    "m478.6",
    "m410.5",
    "h254.6",
}
PLAIN_OR = {"h272.2", "h469.12", "h214.1"}
# Read the qualification in context. The two alternatives are allowed together.
PERMITS_BOTH = {
    "e214.5",
    "e214.6",
    "e207.0",
    "m340.3",
    "m78.5",
    "m301.4",
    "m301.9",
    "m24.4",
    "m313.1",
    "m77.7",
    "h371.1",
    "h371.6",
    "h392.8",
    "h333.10",
    "h333.12",
    "h61.3",
    "h388.10",
    "h269.1",
    "h359.6",
    "h156.10",
    "h335.10",
    "h324.1",
    "h198.13",
    "e437.1",
    "h73.6",
    "h73.7",
    "e264.3",
    "m448.8",
    "m337.9",
    "h361.8",
    "h361.16",
}
# The text also licenses neither. Its initial disjunction cannot be a hard
# requirement. Keep the predicates but impose no relation in classical FOL.
NEITHER = {"m390.3", "m390.5", "m385.2", "h156.1"}
# The subject of these clauses is a dependent entity. A group constant denotes
# all the patients/customers/etc. collectively, distinct in spelling from owner.
ROLE = re.compile(
    r"\b([A-Z][a-z]+)(?: Bianchi)?'s (patients?|customers|suspect|research subjects|clients)\b"
)
# Preserve atomic idioms like above_and_beyond and catch_and_release.
CONJUNCTS = {
    "precise_and_calm",
    "skilled_and_dedicated",
    "large_and_experienced",
    "rare_and_unique",
    "calm_and_understanding",
    "feared_and_respected",
}


def scoped(f, body):
    return f"∀x ({body})" if f.startswith("∀") else body


def implicit(r, f):
    if not f.startswith("∀"):
        return False
    m = re.match(r"(?:for (?:all|every|any)|if an?|an?|all|any|every) ([a-z-]+)\b", r)
    if not m or m[1] in {
        "human",
        "humans",
        "person",
        "persons",
        "people",
        "individual",
        "individuals",
        "being",
        "beings",
    }:
        return False
    # Ignore a restriction already represented in the antecedent.
    p = ATOM.search(f)[1]
    return not (
        "→" in f
        and (
            p.split("_")[0] == m[1].rstrip("s")
            or p.replace("_", " ") in r[: m.end() + len(p)]
        )
    )


def review_line(key, english, original, ledger):
    reasons, flags = [], set()
    r = english.lower()
    f = original
    if implicit(r, f) or key in {"e412.2", "e197.1", "e197.2"}:
        flags.add("implicit_domain")
        reasons.append("Assume the named topic class is the domain of the rule")
    if "Everything" in f:
        flags.add("ambiguous_name")
        reasons.append(
            "Treat Everything as a name as in the generated animal and parasite contexts"
        )
    if role := ROLE.search(english):
        name, relation = role.groups()
        entity = name + relation.title().replace(" ", "")
        assert f"({name})" in f
        f = f.replace(f"({name})", f"({entity})")
        reasons.append(f"Distinguish {name}'s {relation} from {name}")
        if relation.endswith("s"):
            flags.add("collective_reading")
            reasons.append("Represent the group collectively")

    if key in SHIFT or (
        "→ (" in f
        and "∧" in f
        and " then " in r
        and " and " in r.split(" then ")[0]
        and " and " not in r.split(" then ")[1]
        and f.index("→") < f.index("∧")
    ):
        a, b, c = [m[0] for m in ATOM.finditer(f)]
        assert f == scoped(f, f"{a} → ({b} ∧ {c})")
        f = scoped(f, f"({a} ∧ {b}) → {c}")
        reasons.append("The second condition belongs in the antecedent")

    if key in {"m379.8", "m379.12", "h429.0", "h429.12"}:
        f = f.replace(" → ", " ∧ ")
        reasons.append("Because asserts both cause and effect")

    if key in {
        "e97.0",
        "e412.2",
        "e197.1",
        "e197.2",
        "m228.2",
        "h230.4",
        "h230.9",
        "e441.2",
        "e441.6",
    }:
        body = re.sub(r"\(\w+\)", "(x)", f)
        if key.startswith("e441"):
            c = ATOM.search(f)[2]
            body = f"insect({c}) ∧ (insect(x) → ({body}))"
        f = f"∀x ({body})"
        reasons.append(
            "Quantify the generic subject instead of grounding it on the named individual"
        )

    if "⊕" in f:
        if key in INCOMPATIBLE or ("are mutually exclusive" in r and "either" not in r):
            a, b = [m[0] for m in ATOM.finditer(f)]
            f = scoped(f, f"¬({a} ∧ {b})")
            reasons.append("Mutual exclusion forbids both but does not require either")
            if key.startswith(("h466.", "h262.")):
                flags.add("qualified_exclusion")
                reasons.append("The qualification weakens the stated exclusion")
        elif key in NEITHER or "vice versa" in r or "and if " in r or key == "m52.7":
            a, b = [m[0] for m in ATOM.finditer(f)][:2]
            body = f"({a} ∨ ¬{a}) ∧ ({b} ∨ ¬{b})"
            if key == "m390.3":
                a, b, c = [m[0] for m in ATOM.finditer(f)]
                body = f"{a} → (({b} ∨ ¬{b}) ∧ ({c} ∨ ¬{c}))"
            f = scoped(f, body)
            flags.add("unsupported_modality")
            reasons.append(
                "No categorical constraint follows from the modal caveat. Use a tautology as a placeholder"
            )
        elif (
            key in PLAIN_OR
            or key in PERMITS_BOTH
            or re.search(
                r"\bor both\b|not necessarily both|not both is not|not (?:necessarily )?mutually exclusive",
                r,
            )
        ):
            f = f.replace("⊕", "∨")
            reasons.append(
                "Plain or is inclusive"
                if key in PLAIN_OR
                else "The wording allows both alternatives"
            )
        elif (
            "either" in r
            and ", but " in r
            and re.search(
                r"not necessarily|do not often intersect|not consistently|not always", r
            )
        ):
            f = f.replace("⊕", "∨")
            flags.add("qualified_exclusion")
            reasons.append(
                "The caveat suggests the alternatives may overlap. Use inclusive or"
            )

    elif key == "m316.6":
        f = f.replace("∨", "⊕")
        reasons.append("But not both excludes coexistence")

    if (
        "either" in r
        and not re.search(
            r"\bboth\b|mutually exclusive|can't coexist|not at the same time", r
        )
        and ("⊕" in f or "∨" in f)
        and key not in {"m316.7", "m381.3"}
        and "qualified_exclusion" not in flags
    ):
        flags.add("ambiguous_either")
        reasons.append(
            "Either/or without explicit exclusivity. Retain the supplied "
            + ("exclusive" if "⊕" in f else "inclusive")
            + " reading"
        )
    if re.search(
        r"not both (?:to the same|all the time)|not consistently do both|not always both|to the fullest extent|can be mutually exclusive",
        r,
    ):
        flags.add("qualified_exclusion")
        reasons.append(
            "Extent or frequency is not expressible by a categorical exclusion"
        )

    before = f
    f = ATOM.sub(polarity, f).replace("¬¬", "")
    if f != before:
        reasons.append(
            "Represent a negative predicate by explicit negation and cancel double negatives"
        )
    for p, c in ATOM.findall(f):
        if p in CONJUNCTS:
            a, b = p.split("_and_")
            f = f.replace(f"{p}({c})", f"({a}({c}) ∧ {b}({c}))")
            reasons.append("Separate conjoined attributes")
    for old, new, note, flag in ledger.get(key, []):
        if old:
            assert old in f, (key, old, f)
            f = f.replace(old, new)
        if flag:
            flags.add(flag)
        reasons.append(note)
    assert f == original or reasons
    return f, flags, [f"{key} {s}" for s in reasons]


def sources():
    from . import labels

    raw = {}
    for diff in ("easy", "medium", "hard"):
        rows = json.loads(Path(f"data/pq/{diff}.json").read_text())
        for row in rows:
            uid = f"proverqa:{diff}:{row['id']}:q"
            assert uid not in raw
            raw[uid] = row
    assert len(raw) == sum(SPLITS.values())
    for split, n in SPLITS.items():

        def read(name, split=split):
            return [
                json.loads(s)
                for s in (BASE / split / f"{name}.jsonl").read_text().splitlines()
            ]

        prompts, formulas, verdicts = map(read, ("prompts", "fol", "verdicts"))
        assert len(prompts) == n
        for prompt, formula, label in zip(prompts, formulas, verdicts, strict=True):
            uid = prompt["id"]
            assert uid == formula["id"] == label["id"] == prompt["world"] + ":q"
            record = raw.pop(uid)
            text = record["context"]
            assert text == prompt["context"]
            assert record["question"].split("?", 1)[1].strip() == prompt["statement"]
            assert {"A": "True", "B": "False", "C": "Unknown"}[
                record["answer"]
            ] == label["verdict"]
            sentences, lines = [], []
            while text:
                s = next(s for s in record["nl2fol"] if text.startswith(s))
                sentences.append(s)
                lines.append(record["nl2fol"][s])
                text = text[len(s) :].strip()
            sentences.append(prompt["statement"])
            lines.append(record["conclusion_fol"])
            _, diff, key, _ = uid.split(":")
            ps, q = lines[:-1], lines[-1]
            if f"{diff}:{key}" in labels.REPAIRS:
                ps, q = labels.fix(diff, key, ps, q)
            _, ps, q = labels.normalize(ps, q)
            lines = [*ps, q]
            mapping, _ = naming.mapping("proverqa", naming.symbols(lines))
            assert [naming.rename(s, mapping) for s in lines] == [
                *formula["premises"],
                formula["conclusion"],
            ], (uid, lines, mapping, formula)
            yield split, uid, sentences, formula, label["verdict"]
    assert not raw


def reviewed():
    ledger = collections.defaultdict(list)
    for line in Path(__file__).with_suffix(".tsv").read_text().splitlines():
        if line and not line.startswith("#"):
            k, old, new, note, flag = line.split("\t")
            ledger[k].append((old, new, note, flag))
    seen = set()
    result = {}
    for _, uid, sentences, original, verdict in sources():
        _, difficulty, index, _ = uid.split(":")
        lines, flags, notes = [], set(), []
        forms = [*original["premises"], original["conclusion"]]
        for i, (s, f) in enumerate(zip(sentences, forms, strict=True)):
            key = f"{difficulty[0]}{index}." + ("q" if i == len(forms) - 1 else str(i))
            seen.add(key)
            new, fs, ns = review_line(key, s, f, ledger)
            flags.update(fs)
            notes.extend(ns)
            lines.append(new)
        p, q = lines[:-1], lines[-1]
        outcome = solver.solve(p, [q])[0]
        if outcome != verdict:
            flags.add("verdict_disagreement")
            notes.append(
                f"Reviewed formulas solve to {outcome}. Source answer retained separately"
            )
        if outcome == "Inconsistent":
            flags.add("inconsistent")
        result[uid] = {
            "premises": p,
            "conclusion": q,
            "flags": sorted(flags),
            "notes": notes,
        }
    assert set(ledger) <= seen and len(result) == sum(SPLITS.values())
    return result


if __name__ == "__main__":
    import z3

    from .audit import z3_verify
    from .equivalence import formula as z3_formula

    items = reviewed()
    counts = collections.defaultdict(collections.Counter)
    for split, uid, sentences, original, _ in sources():
        item = items[uid]
        p, q = item["premises"], item["conclusion"]
        v = solver.solve(p, [q])[0]
        if v == "Inconsistent":
            sol = z3.Solver()
            sol.add(*(z3_formula(f, {}) for f in p))
            assert sol.check() == z3.unsat, uid
        else:
            z3_verify(("proverqa", uid, p, [q], [v]))

        changed = sum(
            a != b
            for a, b in zip(
                [*p, q], [*original["premises"], original["conclusion"]], strict=True
            )
        )
        counts[split].update(
            {
                "n": 1,
                "sentences": len(sentences),
                "edits": changed,
                "changed": int(changed > 0),
            }
        )
        counts[split].update(item["flags"])
    print(json.dumps(counts, indent=2))
