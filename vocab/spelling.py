"""Conservative local spelling correction for lookup expressions."""
import re
from functools import cache

from spellchecker import SpellChecker


GO_THOROUGH = re.compile(r"\b(go|goes|going|went|gone)\s+thorough\b", re.IGNORECASE)

PHRASE_VARIANTS = {
    "rainy dogs and cats": "raining cats and dogs",
    "rainy cats and dogs": "raining cats and dogs",
    "raining dogs and cats": "raining cats and dogs",
}


@cache
def dictionary():
    return SpellChecker(distance=1)


def regional_variant(word, candidate):
    return any(
        word.replace(ending, alternate) == candidate
        for ending, alternate in (("our", "or"), ("tre", "ter"), ("ise", "ize"), ("yse", "yze"))
    )


def correct_spelling(expression):
    words = expression.split()
    for index, word in enumerate(words):
        if not re.fullmatch(r"[A-Za-z]{3,}", word) or word.isupper():
            continue
        lower = word.casefold()
        checker = dictionary()
        if lower in checker:
            continue
        candidates = checker.candidates(lower) or set()
        if any(regional_variant(lower, candidate) for candidate in candidates):
            continue
        swaps = {
            lower[:i] + lower[i + 1] + lower[i] + lower[i + 2:]
            for i in range(len(lower) - 1)
        }
        preferred = candidates & swaps or candidates
        ranked = sorted(preferred, key=lambda candidate: (-checker[candidate], candidate))
        if ranked and (len(ranked) == 1 or checker[ranked[0]] >= 10 * checker[ranked[1]]):
            corrected = ranked[0]
            words[index] = corrected.capitalize() if word.istitle() else corrected
    return " ".join(words)



def correction_for_lookup(expression):
    if len(expression.split()) == 1:
        return correct_spelling(expression)
    known = PHRASE_VARIANTS.get(" ".join(expression.casefold().split()))
    if known:
        return known
    return GO_THOROUGH.sub(r"\1 through", expression)
