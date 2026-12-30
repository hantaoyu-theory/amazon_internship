"""Translate the controlled English templates directly, without reading the label files.

This is a check on the observed dev inputs. Reject sentences outside these forms.
"""

import re


def attribute(words, subject):
    sign = "¬" if words.startswith("not ") else ""
    name = words.removeprefix("not ").removeprefix("a ").removeprefix("an ")
    if not re.fullmatch("[a-z]+", name):
        raise ValueError(words)
    if name.endswith("puses"):
        name = name[:-2]
    return f"{sign}{name}({subject})"


def pronto(text):
    text = text.removesuffix(".")
    if " are " in text:
        categories, prop = text.lower().split(" are ")
        assert categories.endswith("puses")
        return f"∀x ({categories[:-2]}(x) → {attribute(prop, 'x')})"
    subject, prop = text.split(" is ")
    if subject.startswith(("Every ", "Each ")):
        return f"∀x ({subject.split()[1]}(x) → {attribute(prop, 'x')})"
    return attribute(prop, subject)


def literal(text):
    text = text.lower().replace("bald eagle", "baldeagle").replace("the ", "")
    if " " not in text or text.startswith("not "):
        return attribute(text, "x")
    who, action = text.split(" ", 1)
    name = lambda t: "BaldEagle" if t == "baldeagle" else t.capitalize()
    subject = "x" if who in {"they", "someone", "something", "it"} else name(who)
    if action.startswith(("is ", "are ")):
        return attribute(action.split(" ", 1)[1], subject)
    sign = "¬" if " not " in " " + action else ""
    verb, obj = action.removeprefix("does not ").removeprefix("do not ").split()
    verb = verb.removesuffix("s") + "s"
    assert verb in {"eats", "likes", "needs", "visits", "chases", "sees"}
    return f"{sign}{verb}({subject}, {name(obj)})"


def pw(text):
    text = text.removesuffix(".")
    if text.startswith("If "):
        conditions, head = text[3:].split(" then ")
        ant = [literal(s) for s in conditions.split(" and ")]
        consequence = literal(head)
        varies = conditions.startswith(("someone ", "something "))
    elif " are " in text:
        desc, head = text.lower().removeprefix("all ").split(" are ")
        props, kind = desc.rsplit(" ", 1)
        assert kind in {"people", "things"}
        ant = [attribute(s, "x") for s in props.split(", ")]
        consequence = attribute(head, "x")
        varies = True
    else:
        return literal(text)
    body = ant[0] if len(ant) == 1 else "(" + " ∧ ".join(ant) + ")"
    rule = f"{body} → {consequence}"
    return f"∀x ({rule})" if varies else rule


def from_english(ds, row):
    func = {"proofwriter": pw, "prontoqa": pronto}[ds]
    return [func(s) for s in row["context"].rstrip(".").split(". ")] + [
        func(row["statement"])
    ]
