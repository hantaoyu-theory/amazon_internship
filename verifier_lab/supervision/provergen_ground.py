"""Grounded English clauses for ProverGen. This module receives English only."""

import re

from .provergen_terms import atom, compound, person

NAME = r"(?:(?:Dr|Mrs|Mr|Ms|Prof)\. )?[A-Z][\w\-]*(?: [A-Z][\w\-]*)*"
PRON = r"(?:he|she|they|it|one)"
SUBJECT = re.compile(rf"^({NAME})(?:('s)|')? ?(.*)$")
ROLE = re.compile(
    r"^(patients?|clients?|students?|customers?|friends?|children|family|family members|siblings?|brothers?|sisters?|grandmother|grandfather|fans|followers?|teachers?|employees?|parents?|colleagues?|team(?:mates)?|audience|owners?|guests?|supporters?|members?) (.*)"
)
FLIP = re.compile(
    r"(?<!not )\b(if,? (?:and |but )?only if,?|only if|if|whenever|when|provided that|given that|as long as|since|because|unless) "
)
CAUSE = re.compile(
    r"\b(?:means|implies|suggests|indicates|ensures|signifies|shows|proves|reveals|demonstrates|demands|guarantees|requires|allows|leads to|enables|motivates|prompts|inspires|encourages|causes|helps|allows|results in|makes|drives|requires|necessitates|is reflected in|is evidenced by|is associated with|translates into|permits|qualifies) "
)
SHARED = re.compile(
    r"^(?:enjoys|values|appreciates|loves|likes|favors|promotes|specializes in|studies|seeks|embraces|pursues|possesses|prefers|has|is known for|engages in|respects|displays|believes in|focuses on|encourages|works on|demonstrates|examines|advocates for|supports) "
)
VERB = re.compile(
    r"^(?:[a-z]+s\b|is |has |does |can |will |must |plays |takes |pursues |has |makes |seeks |works |engages |likes |[a-z]+ing )"
)
NONVERB = re.compile(
    r"^(?:[a-z]+ness|[a-z]+ous|[a-z]+ics|others|ideas|values|beliefs|opinions|rights|skills|abilities|interests|practices|thoughts|emotions|projects|hobbies|dreams|plants|animals|cultures|traditions|customs|days|perspectives|arts|sports|crafts|alternatives|interactions|arts|artifacts|discoveries|exhibits|passions|interests|sciences|experiments|properties|techniques|solutions|goals|theories|languages|experiences|tactics|details|jobs|activities|systems|diseases|conditions|bugs|characteristics|plants|herbs|tasks|minerals|rules|students|patients|games|concepts|letters|habits|objects|fungus|species|articles|dishes|objects|peers|assets|methods|trains|roles|problems|people|elements)(?: |$)"
)


def paren(f):
    return "(" + f + ")" if any(op in f for op in "∧∨⊕→↔") else f


def clause(text, name):
    s = re.sub(
        rf"^(?:(?:then|so|that|also|as a result|in turn|consequently)\b,? )*(?:{PRON} |{re.escape(name.replace('_', ' '))} )?",
        "",
        text.strip(" ,.;"),
    )
    return re.sub(
        rf"\b(or|and) (?:{PRON}|{re.escape(name.replace('_', ' '))}) ", r"\1 ", s
    )


def shared(p):
    m = SHARED.match(p)
    if not m:
        return p, []
    first = m[0]
    parts = re.split(r"( or | and )", p)
    if len(parts) == 3 and not re.search(r"\beither ", p):
        other = parts[2].strip()
        if (
            (not VERB.match(other) or NONVERB.match(other))
            and not other.startswith(("both", "possibly ", "neither "))
            and not re.search(r"^(?:be|have|do|become) ", other)
        ):
            return "".join(parts[:2]) + first + other, ["shared_head"]
    return p, []


def logic(p, name):
    """Distinguish a choice from the weaker statement that both cannot hold."""
    p = clause(p, name).replace("and/or", "or")
    flags = []
    match = re.match(
        r"(.+?, but not both), (?:in order to |to |as a means of )(.+)$", p
    )
    if match:
        f, local = logic(match[1], name)
        return f"{atom(match[2], name)} → {paren(f)}", local + ["purpose_condition"]
    if " exclusively or " in p and p.endswith(" exclusively"):
        p = p.replace(" exclusively", "") + " (but not both)"
    if (
        " or " in p
        and ", but " in p
        and re.search(
            "not necessarily|not always|no requirement|not a requirement|do not necessarily|not mutually exclusive|not exclusive|not related",
            p.split(", but ")[-1],
        )
    ):
        p = p.split(", but ")[0] + " (or both)"
    if (
        " or " in p
        and "(or both)" not in p
        and p.endswith(
            (", or possibly both", ", or a combination of both", ", or both")
        )
    ):
        p = p.rsplit(",", 1)[0] + " (or both)"
    p = re.sub(
        r"^(?:does|has) (?:one of (?:two|these|the following)|one or the other)(?: things)?: (?:he |she |it )?",
        "",
        p,
    )
    if re.search(r"\bchoose between |\bchoice between ", p) and " and " in p:
        choices = re.split(r"\b(?:choose|choice) between ", p)[-1].split(",")[0]
        return " ⊕ ".join(atom(x, name) for x in choices.split(" and ")), [
            "choice_gerund"
        ]
    if " and " in p and " or " not in p:
        m = re.match(
            r"(?:cannot|can't|can not|does not|doesn't|is not|isn't|never)(?: be| do| have)? (?:both )?(.+?) and (.+?)(?: at (?:the same time|once)| simultaneously)?$",
            p,
        )
        if m and re.search(r"\bboth\b|same time|simultaneously|at once", p):
            x, y = m.groups()
            return f"¬({atom(x, name)} ∧ {atom(y, name)})", flags
        p = p.removeprefix("neither ")
    if "neither " in p and " nor " in p:
        a, b = p.split("neither ")[-1].split(" nor ", 1)
        return f"¬({atom(a, name)} ∨ {atom(b, name)})", flags
    # Explicit choice markers in postposed qualifiers.
    if " or " in p or "either " in p:
        head, sep, tail = p.rpartition(", ")
        if sep and (
            re.search(
                r"\bboth\b|not simultaneously|not at the same time|one of (?:the|these)|not (?:necessarily )?related|not necessarily|not mutually exclusive|only one|not the other|cannot coexist|one at a time|at most one|one or the other|not exclusive|never together",
                tail,
            )
            and not tail.startswith(("if ", "when ", "unless "))
        ):
            if " or " not in head and ", " in head:
                head = " or ".join(head.rsplit(", ", 1))
            if " or " in head:
                if re.search(
                    r"not necessarily|not always|rarely|seldom|unlikely|not (?:mutually )?exclusive|not related|not required|not (?:be )?limited|no need|not impossible|not necessarily|n't necessarily|necessarily|possible (?:to|for)|can (?:also )?(?:do |be |have )?both",
                    tail,
                ):
                    p = head + " (or both)"
                elif re.search(
                    r"\bnot\b|cannot|can't|n't |never|one (?:of|at a time|or the other)|only one|at most one|mutually exclusive",
                    tail,
                ):
                    p = head + " (but not both)"
                else:
                    p = head + " (or both)"
        p = p.replace(", or ", " or ")
        if "either " in p and " or " not in p and ", " in p:
            p = " or ".join(p.rsplit(", ", 1))
    if (
        re.search(
            r"\b(?:implies|if|given that|provided|result|since|because|means|makes them|enables|together|necessarily|hence|therefore|thus|in turn|as such|either of|one of the|depending|neither|without|by virtue|mutually)\b|[;:]",
            p,
        )
        and "not necessarily both" not in p
        and "not if " not in p
    ):
        flags.append("unusual_clause")
    if (
        (", " in p and not re.fullmatch(r".*, but not (?:necessarily )?both", p))
        or " and " in p
        and " or " in p
    ):
        flags.append("complex_coordination")
    p, extra = shared(p)
    if " or " in p and " and " in p:
        from .provergen_terms import connective

        base, op, local = connective(p)
        sides = [logic(x.removeprefix("either "), name) for x in base.split(" or ")]
        return (" " + op + " ").join(
            paren(x[0]) for x in sides
        ), flags + extra + local + [k for _, ls in sides for k in ls]
    f, local = compound(p, name)
    return f, flags + extra + local


GENERAL_EITHER = {
    "Either every horse follows commands or it has strong instincts.": (
        "follow_commands(x) ∨ have_strong_instincts(x)",
        ["implicit_domain", "ambiguous_either"],
    ),
    "Either everyone gains practical experience or they pursue higher education.": (
        "gain_practical_experience(x) ∨ pursue_higher_education(x)",
        ["ambiguous_either"],
    ),
    "Either everyone possesses natural talent or they put in a lot of effort.": (
        "possess_natural_talent(x) ∨ put_in_lot_of_effort(x)",
        ["ambiguous_either"],
    ),
    "Either an appreciation for the culture or proficiency in the local language (or both) develops in anyone who fully engages with a community.": (
        "fully_engage_with_community(x) → (appreciate_culture(x) ∨ proficient_in_local_language(x))",
        [],
    ),
    "Either applying theory to practice or studying cognitive development can be a path to making a meaningful impact in the field of education, and one does not necessarily need to do both.": (
        "(apply_theory_to_practice(x) ∨ study_cognitive_development(x)) → make_meaningful_impact_in_education(x)",
        [],
    ),
    "Either people develop new skills or meet new people, but it doesn't always involve both.": (
        "develop_new_skills(x) ∨ meet_new_people(x)",
        [],
    ),
}


def ground(s):
    if s in GENERAL_EITHER:
        base, flags = GENERAL_EITHER[s]
        return f"∀x ({base})", flags.copy()
    text = s.strip(" .").replace("’", "'")
    flags = []
    front = text.startswith("Either ")
    if front:
        text = text[7:]
    if text.startswith("The "):
        text = text[4:]
        flags.append("description")
        if text[:1].islower():
            text = text[:1].upper() + text[1:]
    hit = SUBJECT.fullmatch(text)
    if not hit:
        return None
    name = person(hit[1])
    poss = hit[2]
    p = hit[3].strip(" ,")
    if not p or name in {
        "A",
        "An",
        "Anyone",
        "Every",
        "If",
        "Everyone",
        "For",
        "Any",
        "By",
        "Given",
        "All",
        "Those",
        "People",
        "Some",
        "As",
        "When",
        "Someone",
        "Individuals",
        "Being",
        "Having",
        "In",
        "Not",
        "With",
        "According",
        "Only",
    }:
        return None
    if front:
        p = "either " + p
    if poss:
        role = ROLE.match(p)
        if role:
            p = role[2]
            f, fs = logic(p, name)
            return re.sub(
                r"\b(?=[a-z]\w*\()", role[1].replace(" ", "_") + "_", f
            ), fs + ["role_subject"]
        else:
            flags.append("possessive")
    flip = FLIP.search(p)
    if flip and (flip[1] != "as long as" or not re.search("both", p[flip.end() :])):
        left, right = p[: flip.start()].strip(", "), p[flip.end() :]
        trigger = flip[1]
        a, f1 = logic(left, name)
        b, f2 = logic(right, name)
        if trigger == "only if":
            f = f"{paren(a)} → {paren(b)}"
        elif "only if" in trigger:
            f = f"{paren(a)} ↔ {paren(b)}"
        elif trigger == "unless":
            f = f"{paren(a)} ∨ {paren(b)}"
        else:
            f = f"{paren(b)} → {paren(a)}"
        return f, flags + f1 + f2
    if poss and (cause := CAUSE.search(p)) and cause.start():
        left = p[: cause.start()].strip(", ")
        right = re.sub(
            r"^(?:that |(?:her|him|them|it) to |(?:him|her|them) |for (?:him|her|them) to )",
            "",
            p[cause.end() :],
        )
        a, f1 = logic(left, name)
        b, f2 = logic(right, name)
        return f"{paren(a)} → {paren(b)}", flags + f1 + f2 + ["implicit_rule"]
    m = re.match(
        r"(.+?), (?:and )?(?:as a result,?|so|thus|therefore|hence|consequently,?|which (?:means|indicates|implies|shows)(?: that)?) (.*)$",
        p,
    )
    if m:
        a, f1 = logic(m[1], name)
        b, f2 = logic(m[2], name)
        return f"{paren(a)} ∧ {paren(b)}", flags + f1 + f2 + ["causal_facts"]
    if poss:
        p = re.sub(
            r"^(body|skin|hair|personality|work|approach|eyes|career|heart|health) (is|are) (?!either )(.*)$",
            r"\2 \3 \1",
            p,
        )
    f, f1 = logic(p, name)
    return f, flags + f1
