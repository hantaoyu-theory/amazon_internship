"""Shared, answer-blind lexical and Boolean rules for ProverGen English."""

import re
import unicodedata
from functools import lru_cache

from . import naming


def person(name):
    name = re.sub(r"^(?:Dr|Mr|Mrs|Ms|Prof)\.?\s+", "", name.strip())
    name = re.sub(r"(?:'s|’s)$", "", name.strip(" .,"))
    val = "_".join(re.findall(r"[0-9a-zA-Z]+", unicodedata.normalize("NFKD", name)))
    if not val or not val[0].isalpha():
        raise ValueError(f"invalid name {name!r}")
    return val


NEG = re.compile(
    r"^(?:(?:does|do|did|is|are|will|would|could|might|can|must|should|has|have|was|were) not |cannot |can't |(?:is|was|do|does|did|has|have|could|would|should)n't |not |never )"
)
AUX = re.compile(
    r"^(?:can|could|will|would|may|must|should|might|does|do|is|are|be|was|were|being|both|also|either|then|is able to|are able to|able to) "
)
ART = {"a", "an", "the"}
POSS = {
    "his",
    "her",
    "their",
    "its",
    "one's",
    "our",
    "your",
    "himself",
    "herself",
    "themselves",
    "itself",
}


@lru_cache(maxsize=100000)
def atom(phrase, subject):
    """Translate a single verb phrase under the benchmark's atemporal reading."""
    raw = phrase.strip(" ,.()").casefold().replace("’", "'").strip()
    p = raw
    neg = False
    while True:
        if NEG.match(p):
            p = NEG.sub("", p, 1)
            neg = not neg
        elif AUX.match(p):
            p = AUX.sub("", p, 1)
        elif re.match(r"^(?:has|have) no ", p):
            p = "have " + p.split(" ", 2)[-1]
            neg = not neg
        elif p.startswith("no "):
            p = p[3:]
            neg = not neg
        else:
            break
    p = re.sub(r"\b(?:one's|own) ", "", p).replace("'s ", " ")
    pieces = re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKD", p))
    parts = [
        w
        for i, w in enumerate(pieces)
        if w not in ART and not (w in POSS and i + 1 < len(pieces))
    ]
    if not parts:
        raise ValueError(f"empty phrase {raw!r}")
    prop = naming.canonical("proverqa", "_".join(parts))
    if not prop[0].isalpha():
        prop = "has_" + prop
    return ("¬" if neg else "") + prop + "(" + subject + ")"


INCL = re.compile(
    r"(?:[ ,;(]+)(?:(?:or |and |but )?(?:possibly |perhaps |even |potentially |not necessarily )?both(?: of (?:them|these|the above|these things))?(?: (?:are )?possible)?|(?:but |and )?(?:they |she |he |it )?(?:can |could |may |might |possibly |can also |may also |could also |possibly do |can potentially |can potentially do |(?:it is )?possible to )(?:do |be |have )?both(?: (?:at (?:once|the same time)|simultaneously))?)\)?$",
    re.IGNORECASE,
)
EXCL = re.compile(
    r"(?:[ ,;(]+)(?:(?:but |and |yet |though |although |however |(?:as )?)?(?:(?:they|she|he|it|one) )?(?:not|cannot|can't|can not|doesn't|does not|do not|don't|never|won't|will not|could not|is not|isn't|should not|must not|are not|can never|would not|may not)(?: (?:do|be|have|achieve|pursue|exhibit|engage in|choose|possess|if (?:he|she|it) (?:does|has|is)))? both(?: (?:at (?:once|the same time)|simultaneously|together))?)\)?$",
    re.IGNORECASE,
)


def connective(phrase):
    """Return the remaining phrase, choice connective and any scope flags."""
    p = phrase.strip(" .,").replace("’", "'")
    either = bool(re.search(r"\beither\b", p, re.IGNORECASE))
    exclusive = EXCL.search(p)
    inclusive = INCL.search(p)
    if exclusive and (not inclusive or exclusive.start() <= inclusive.start()):
        return p[: exclusive.start()].strip(" ,("), "⊕", []
    if inclusive:
        return p[: inclusive.start()].strip(" ,("), "∨", []
    return p, "∨", ["ambiguous_either"] if either else []


def compound(phrase, subject):
    """Translate a verb phrase, omitting outer parentheses for a single formula."""
    p = phrase.strip(" .,").replace("’", "'")
    flags = []
    if " or " in p:
        p, op, flags = connective(p)
        prefix, sep, both = p.partition("either ")
        if sep:
            if prefix.strip().lower() in {
                "is",
                "are",
                "can",
                "must",
                "will",
                "has",
                "have",
                "may",
                "could",
                "should",
                "would",
                "might",
                "can be",
                "will be",
                "may be",
                "can also",
                "also",
                "is able to",
                "can do",
                "is capable of",
                "is a",
                "was",
                "were",
                "is seen as",
            }:
                # A shared "has" also governs the second noun phrase.
                prefix = (
                    prefix
                    if prefix.strip().lower() in {"has", "have", "is capable of"}
                    else ""
                )
            p = both
        else:
            prefix = ""
        parts = p.split(" or ")
        if len(parts) != 2:
            flags.append("compound_choice")
        return (" " + op + " ").join(atom(prefix + x, subject) for x in parts), flags
    if " and " in p:
        p = re.sub(r"\bboth ", "", p, count=1)
        parts = p.split(" and ")
        if len(parts) > 2:
            flags.append("compound_conjunction")
        return " ∧ ".join(atom(x, subject) for x in parts), flags
    return atom(p, subject), flags
