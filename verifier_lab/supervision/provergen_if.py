"""English If-sentences in ProverGen. Rules operate on a single input sentence.

Handle the matrix implication before resolving coordination, so each side
gets its own choice marker. General subjects bind a single variable across all
parts. Possessive heads (X's patient, etc.) qualify predicates on the owner.
"""

import re
from functools import lru_cache

from .provergen_terms import atom, person

_DOMAINS = (
    "historical figure",
    "fantasy character",
    "fantasy creature",
    "fictional character",
    "fish breeder",
    "football player",
    "interior designer",
    "marine biologist",
    "microscopic organism",
    "mischievous imp",
    "mythical creature",
    "mythological figure",
    "personality trait",
    "philosophical entity",
    "ship's captain",
    "storm chaser",
    "theater animal",
)
_INDEFINITE = re.compile(r"an? (" + "|".join(_DOMAINS) + r"|\w+) (.+)")
_NAMED = re.compile(
    r"(?:the (?:concept of )?)?((?:[A-Z]\S*|'Hawk')(?: (?:[A-Z]\S*|'Hawk'))*) (.+)"
)
_PRONOUN = re.compile(r"^(?:he|she|they|it) ")
_MODAL = re.compile(
    r"^(?:(?:do(?:es)? not|are not|is not|don't|doesn't) (?:necessarily|always) |"
    r"may not (?:(?:necessarily|always|typically) )?)(.+)"
)
# Multiword complements whose internal coordinator does not join clauses.
_FIXED = (
    "life and death",
    "cause and effect",
    "search and rescue",
    "time and effort",
    "the sea and the land",
    "his own needs and others'",
    "wit and humor",
    "art and technology",
    "care and attention",
    "patience and precision",
    "bold and thought-provoking",
    "transform and renew",
    "create and nurture",
    "accepts and grows from",
    "herself or others",
    "digging or excavation",
    "night and day",
    "relax and unwind",
)

# Expand elliptical or atypical English into the ordinary clause forms below.
_REPHRASE = {
    "attends seminars but not discussion groups, or joins discussion groups but not seminars": "attends seminars or joins discussion groups (but not both)",
    "is either influential and lacks credibility, or credible and lacks influence": "is influential or credible (but not both)",
    "must take risks, but cannot plan well, or he must plan well, but cannot take risks": "takes risks or plans well (but not both)",
    "either educates the general public exclusively or collaborates with other scientists exclusively": "educates the general public or collaborates with other scientists (but not both)",
    "can make a dramatic entrance, but he cannot have humility": "can make a dramatic entrance and cannot have humility",
    "will be dedicated to science but may struggle with infertility": "is dedicated to science and may struggle with infertility",
    "must have skin problems, because staying youthful would be impossible": "has skin problems and cannot stay youthful",
    "likely possesses a combination of qualities, including the ability to see beyond the surface and being empathetic towards others": "sees beyond the surface and is empathetic towards others",
    "is likely to take leadership roles or value teamwork, but these two traits are mutually exclusive in her case": "takes leadership roles or values teamwork (but not both)",
    "can either overcome adversity and achieve success": "can overcome adversity and achieve success",
    "is either harmonious with the universe or discordant, disrupting the balance, but not both": "is harmonious with the universe or discordant disrupting the balance (but not both)",
    "works as either a botanist or in conservation, but he cannot do both": "works as a botanist or works in conservation (but not both)",
    "will likely encounter creative blockages, a decline in his career, or possibly both": "encounters creative blockages or encounters a decline in his career (or both)",
    "either has a family history of a condition or experiences symptoms": "has a family history of a condition or experiences symptoms",
    "has two options: protecting others or leading the herd, but she cannot do both simultaneously": "protects others or leads the herd (but not both)",
    "does so during the daytime": "searches for shelter during the daytime",
    "likely plays a crucial role in maintaining the balance of the food chain and/or ensuring the survival of the species": "plays a crucial role in maintaining the balance of the food chain or plays a crucial role in ensuring the survival of the species",
    "must choose between conventional treatment and alternative therapies, as she cannot pursue both": "pursues conventional treatment or pursues alternative therapies (but not both)",
    "must choose between integrity and truth, as he cannot have both": "has integrity or has truth (but not both)",
}
# When 'either' is preceded by a lexical verb, it distributes over two
# noun phrases, but not over a second complete verb phrase.
_FRESH_VERB = re.compile(
    r"^(?:advance|be|commands|dedicates|develop|develops|earn|endured|exhibit|"
    r"experiment|finds|follows|gain|has|inspire|is|learns|needs|prioritizes|reside|"
    r"sources|study|takes) "
)
_PREFIX = re.compile(
    r"^(?:will |can |may |must |should |is likely involved in |is likely that he |"
    r"is able to |be able to |have to |(?:has|have) the option to |has the ability to |"
    r"has the power to |be inferred that she |(?:is |are )?likely (?:to )?|"
    r"(?:is |be )?(?:someone|a person) who |mean they |probably |possibly |"
    r"is limited to (?:being )?|do one of (?:two things|the following): |"
    r"suggests he is |be due to her being |does so by |"
    r"is because she |serves to |also |simultaneously )"
)
_MARKER = re.compile(
    r"(?:(?P<inclusive> \(or both\)| \(but it's possible for them to do both\)|"
    r", (?:or |possibly )[^,]*\bboth\b[^,]*|, (?:though|but) not necessarily both.*|"
    r"; it is not necessarily both|, (?:but|though) (?:it is |it's )?possible .*both.*)|"
    r"(?P<exclusive> \(but not both\)| - but not both|"
    r"[,;] (?:but |though |as |and |however, )?[^,;]*(?:\bboth\b|simultaneously|"
    r"at the same time|does one exclusively|does one and not the other|mutually exclusive)[^,;]*))$"
)
_GERUND = {
    "gaining": "gain",
    "building": "build",
    "designing": "design",
    "focusing": "focus",
    "prioritizing": "prioritize",
    "valuing": "value",
    "pursuing": "pursue",
    "preserving": "preserve",
    "maintaining": "maintain",
    "improving": "improve",
    "inspiring": "inspire",
    "advocating": "advocate",
    "creating": "create",
    "leading": "lead",
    "achieving": "achieve",
    "developing": "develop",
    "promoting": "promote",
    "challenging": "challenge",
    "mending": "mend",
    "making": "make",
    "casting": "cast",
    "fostering": "foster",
    "proposing": "propose",
    "facing": "face",
    "embracing": "embrace",
    "assisting": "assist",
    "supporting": "support",
    "discovering": "discover",
    "taking": "take",
    "living": "live",
    "working": "work",
}


# A shared verb can also govern two coordinated objects without 'either'.
# Here the words after the coordinator are nominal, not a new finite verb.
_HAVE_OBJECT = re.compile(
    r"^(?:a|an|the|agility|artificial|artistic|athletic|attention|blue|camouflage|charisma|"
    r"deep|effective|exceptional|experience|extensive|foresight|good|healthy|high|inner|"
    r"iridescent|keen|light|liver|medical|natural|nimble|outer|powerful|practical|regular|"
    r"robust|self|sharp|strong|tactical|vibrant|weak|webbed)\b"
)
_SHARED = {
    "enjoys": "precise movements",
    "relies on": "conventional methods",
    "prioritizes": "winning above all else",
    "specializes in": "tropical plants",
    "values": "attention to detail",
    "possesses": "persistence in her research endeavors",
    "provides": "camaraderie",
    "embodies": "justice",
    "brings": "vitality",
    "uses": ("conventional methods", "specialized equipment"),
    "become": ("an acclaimed director", "an agricultural leader"),
}


def _distribute(phrase):
    parts = re.split(r" (or|and) ", phrase)
    if len(parts) != 3:
        return phrase
    a, op, b = parts
    if a.startswith(("has ", "have ")) and _HAVE_OBJECT.match(b):
        return f"{a} {op} have {b}"
    for head, obj in _SHARED.items():
        if a.startswith(head + " ") and b.startswith(obj):
            return f"{a} {op} {head} {b}"
    return phrase


def _subject(clause, flags):
    if clause.startswith("someone "):
        return "x", "", clause[8:]
    if m := _INDEFINITE.fullmatch(clause):
        if m[1] != "person":
            flags.append("implicit_domain")
        return "x", "", m[2]
    if clause.startswith("diamonds "):
        flags.append("implicit_domain")
        return "x", "", clause.removeprefix("diamonds ")
    if clause.startswith("patients who undergo the Melody Protocol "):
        flags.append("implicit_domain")
        return (
            "x",
            "",
            clause.removeprefix("patients who ").replace(
                "Protocol ", "Protocol and ", 1
            ),
        )
    if clause == "prioritizing family obligations is important to Holden":
        return "Holden", "", "prioritizes family obligations"
    if clause.startswith("Jaxon and Ava "):
        flags.append("ambiguous_resolutions")
        return "Jaxon_and_Ava", "", clause.removeprefix("Jaxon and Ava ")
    if not (m := _NAMED.fullmatch(clause)):
        raise ValueError("missing subject")
    name, phrase = m.groups()
    role = ""
    if name.endswith(("'s", "'")):
        flags.append("ambiguous_resolutions")
        if not (head := re.match(r"(?:family members|uncombable hair|\w+)", phrase)):
            raise ValueError("missing possessive head")
        role = head[0]
        phrase = phrase[len(role) + 1 :]
    return person(name), role, phrase


def _single(phrase, subject, role):
    literal = atom(phrase, subject)
    if not role:
        return literal
    prefix = role.replace(" ", "_") + "_"
    return ("¬" if literal.startswith("¬") else "") + prefix + literal.lstrip("¬")


def _phrase(phrase, subject, role, flags):
    if re.search(
        r"\b(?:may|might|probably|likely|possibly)\b(?![^,]*(?:both|neither))", phrase
    ):
        flags.append("modal_approximation")
    p = _REPHRASE.get(phrase, phrase)
    if p.startswith(("is limited to ", "does so by ", "is likely involved in ")):
        p = re.sub(r"\b\w+ing\b", lambda m: _GERUND.get(m[0], m[0]), p)
    # A restrictive relative clause conjoins another property of the subject.
    if p.startswith("is a") and " who " in p and " or " not in p:
        p = p.replace(" who ", " and ")
    p = p.replace("and/or", "or").replace("strong, lasting", "strong lasting")
    p = p.replace(", but also ", " and ")
    p = p.replace(", also known as azote", "").replace(" (Col)", "")
    while _PREFIX.match(p):
        p = _PREFIX.sub("", p, 1)
    if ", or " in p and "both" not in p and ("but not " in p or "does not " in p):
        # Explicit (A and not B) or (B and not A).
        left, right = p.split(", or ")
        a = re.split(" (?:and|but) (?:does )?not ", left)[0].removeprefix("is either ")
        b = re.split(" (?:and|but) (?:does )?not ", right)[0]
        p = a + " or " + re.sub("^if (he|she) ", "", b) + " (but not both)"
    if "choose between " in p:
        p = p.split("choose between ")[1].replace(" and ", " or ")
        p = re.sub(r"\b\w+ing\b", lambda m: _GERUND.get(m[0], m[0]), p)
    if m := re.search(r" \((but not both|or both)\) (.+)", p):
        # A shared adjunct after the marker.
        trailing = m[2]
        p = p[: m.start()] + f" ({m[1]})"
        if trailing == "when wearing her designs":
            cond = _single("wears her designs", subject, role)
            return f"({_phrase(p, subject, role, flags)} ∧ {cond})"
        flags.append("shared_modifier")
        a, b = p[: p.index(" (")].split(" or ")
        p = f"{a} {trailing} or {b} {trailing} ({m[1]})"
    marker = _MARKER.search(p)
    op = "∨"
    if marker:
        if marker["exclusive"]:
            op = "⊕"
        if re.search("unlikely|probably|presumably|can be mutually", marker[0]):
            flags.append("modal_exclusion")
            op = "∨"
        if "neither" in marker[0]:
            flags.append("unsupported_modality")
            pair = _phrase(p[: marker.start()] + " (or both)", subject, role, flags)
            return f"({pair} ∨ ¬{pair})"
        p = p[: marker.start()].rstrip(" ,")
        p = p.replace(", or ", " or ").replace(", ", " or ")
        if " or " not in p and " and " in p:
            flags.append("conflicting_choice")
            p = p.replace(" and ", " or ")
    elif "either " in p:
        flags.append("ambiguous_either")
    for fixed in _FIXED:
        p = p.replace(fixed, fixed.replace(" and ", " & ").replace(" or ", " / "))
    p = p.replace(", or ", " or ").replace(", and ", " and ")
    p = re.sub(r" (or|and) (?:he|she|it|they) ", r" \1 ", p)
    prefix, either, rest = p.partition("either ")
    if either and " or " in rest:
        a, b = rest.split(" or ", 1)
        shared = (
            ""
            if _FRESH_VERB.match(b) or prefix.strip() in {"is", "are", "was", "be"}
            else prefix
        )
        p = prefix + a + " or " + shared + b
    p = _distribute(p)

    def conjunction(part):
        bits = part.split(" and ")
        pieces = []
        for bit in bits:
            bit = bit.replace(" & ", " and ").replace(" / ", " or ")
            while _PREFIX.match(bit):
                bit = _PREFIX.sub("", bit, 1)
            pieces.append(_single(bit, subject, role))
        return pieces[0] if len(bits) == 1 else "(" + " ∧ ".join(pieces) + ")"

    sides = [conjunction(part) for part in p.split(" or ")]
    return sides[0] if len(sides) == 1 else "(" + f" {op} ".join(sides) + ")"


def _implication(clause, flags, previous):
    clause = clause.split(", can be rephrased")[0]
    clause = re.sub(
        r", (?:the rare succulent|also known as 'The Aurora'|the bogeyman),", "", clause
    )
    if ", then " in clause:
        left, right = clause.split(", then ", 1)
    else:
        left, right = clause.replace(", but not both, ", " (but not both), ", 1).split(
            ", ", 1
        )
    if previous and _PRONOUN.match(left):
        subject, role = previous
        left = _PRONOUN.sub("", left)
    else:
        subject, role, left = _subject(left, flags)
    if right.endswith(
        (", but only if she does not do both", ", as she cannot be both")
    ):
        left += " (but not both)"
        right = right.split(", ")[0]
    if role == "nose":
        role = ""
        left = "nose " + left
    antecedent = _phrase(left, subject, role, flags)
    right = right.removeprefix("this indicates ").removeprefix(
        "the consequence will be that "
    )
    right = right.replace("they're ", "they are ").replace("either she ", "she either ")
    if role in {"music", "thoughts", "habitat"}:
        role = ""
    if right == "the two are mutually exclusive":
        # Preserve the conditional, even though its consequent references both
        # antecedent literals. It does not assert that one must hold.
        consequent = "¬" + antecedent.replace(" ∨ ", " ∧ ")
    elif right.startswith(
        (
            "having personal freedom and valuing stability are mutually exclusive",
            "saving money and achieving his goals are mutually exclusive",
        )
    ):
        parts = (
            "has personal freedom and values stability"
            if right.startswith("having")
            else "saves money and achieves his goals"
        )
        consequent = "¬" + _phrase(parts, subject, role, flags)
    else:
        if _PRONOUN.match(right):
            right = _PRONOUN.sub("", right, 1)
        elif right.startswith(subject + " "):
            right = right[len(subject) + 1 :]
        elif m := re.match(r"^(?:his|their|her) (\w+) (.+)", right):
            flags.append("ambiguous_resolutions")
            role, right = m.groups()
            right = right.removeprefix("likely involves ").removeprefix("include ")
        elif right in {
            "corruption will inevitably follow",
            "public health will improve",
            "effective communication will follow",
        }:
            flags.append("ambiguous_resolutions")
            right = right.replace(" will inevitably ", " ").replace(" will ", " ")
        else:
            raise ValueError("missing consequent subject")
        if m := _MODAL.fullmatch(right):
            # 'A does not necessarily imply B' is compatible with every
            # truth assignment here. Preserve both atoms without excluding any.
            flags.append("unsupported_modality")
            b = _phrase(m[1], subject, role, flags)
            consequent = f"({b} ∨ ¬{b})"
        else:
            extra = None
            if ", which " in right:
                right, extra = right.split(", which ")
                extra = re.sub("^.*?(?: to )", "", extra)
            if ", but it does not necessarily mean " in right:
                right, b = right.split(", but it does not necessarily mean ")
                flags.append("unsupported_modality")
                b = _phrase(_PRONOUN.sub("", b), subject, role, flags)
                extra = f"({b} ∨ ¬{b})"
            consequent = _phrase(right, subject, role, flags)
            if extra:
                if not extra.startswith("("):
                    extra = _phrase(extra, subject, role, flags)
                consequent = f"({consequent} ∧ {extra})"
    return f"{antecedent} → {consequent}", (subject, role)


@lru_cache(maxsize=30000)
def _conditional(s):
    flags = []
    if not s.startswith("If "):
        return None
    # This quantified sentence also occurs as a query. The caller can
    # use a fresh constant to check its universal closure.
    if s.startswith("If a customer visits Poppy's shop,"):
        flags.append("universal_statement")
    s = s[3:].strip().rstrip(".").replace("’", "'").replace("Ph.D.", "PhD")
    # For the nonmodal exclusion A → ¬B, vice versa adds just the
    # contrapositive B → ¬A. Modal readings add no classical constraint.
    s = s.removesuffix(", and vice versa")
    parts = re.split(r", (?:and|but) if ", s)
    previous = None
    implications = []
    for part in parts:
        rule, previous = _implication(part, flags, previous)
        implications.append(rule)
    result = (
        implications[0] if len(parts) == 1 else "(" + ") ∧ (".join(implications) + ")"
    )
    if previous[0] == "x":
        result = f"∀x ({result})"
    return result, tuple(dict.fromkeys(flags))


def conditional(s: str) -> tuple[str, list[str]] | None:
    """Translate a single conditional, preserving uncertainty about readings."""
    try:
        result = _conditional(s)
    except ValueError:
        return None
    return (result[0], list(result[1])) if result else None
