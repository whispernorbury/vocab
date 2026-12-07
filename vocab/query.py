"""Vocabulary keys extracted from lookup requests for history storage."""
import re


COMPARISONS = (
    re.compile(r"(.+?)\s+(?:vs\.?|versus)\s+(.+)", re.IGNORECASE),
    re.compile(
        r"(?:(?:what(?:'s| is) |tell me )?the )?(?:difference|distinction) (?:between|of) (.+?) and (.+)",
        re.IGNORECASE,
    ),
    re.compile(r"how (?:is|are) (.+?) different from (.+)", re.IGNORECASE),
    re.compile(r"how (?:does|do) (.+?) differ from (.+)", re.IGNORECASE),
    re.compile(r"compare (.+?) (?:with|to|and) (.+)", re.IGNORECASE),
)
LOOKUPS = (
    re.compile(r"what (?:does|do) (.+?) mean", re.IGNORECASE),
    re.compile(r"what(?: is|'s) the meaning of (.+)", re.IGNORECASE),
    re.compile(r"meaning of (.+)", re.IGNORECASE),
    re.compile(r"(.+?) meaning", re.IGNORECASE),
    re.compile(r"(?:define|explain) (.+)", re.IGNORECASE),
)
TERM = re.compile(r"[a-zA-Z][a-zA-Z’' -]{0,79}")


def term_text(value):
    return " ".join(value.strip(" `'\"“”?!").split())


def lookup_terms(query, declared=()):
    cleaned = term_text(query)
    for pattern in (*COMPARISONS, *LOOKUPS):
        match = pattern.fullmatch(cleaned)
        if match:
            terms = tuple(map(term_text, match.groups()))
            if all(TERM.fullmatch(term) for term in terms):
                return terms

    if cleaned.count("/") == 1:
        left, right = map(term_text, cleaned.split("/"))
        if TERM.fullmatch(left) and TERM.fullmatch(right):
            prefix, _, _ = left.rpartition(" ")
            if prefix and " " not in right:
                right = f"{prefix} {right}"
            return left, right

    if declared and all(
        TERM.fullmatch(term) and re.search(rf"(?<!\w){re.escape(term)}(?!\w)", cleaned, re.IGNORECASE)
        for term in declared
    ):
        return declared
    return (query,)
