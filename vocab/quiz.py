"""Practice questions built from saved definitions and example sentences."""
import random
import re
from collections import deque
from dataclasses import dataclass

from vocab.storage import normalize

EXAMPLE = re.compile(r"(?im)^\s*[*-]?\s*\*{0,2}(?:natural English )?example(?:[ \t]+[1-3])?\*{0,2}:\*{0,2}\s*([^\n]+)")


IRREGULAR_FORMS = {
    "bear": ("bore", "borne"),
    "break": ("broke", "broken"),
    "bring": ("brought",),
    "come": ("came", "coming"),
    "find": ("found",),
    "get": ("got", "gotten"),
    "give": ("gave", "given"),
    "go": ("went", "gone"),
    "hold": ("held",),
    "keep": ("kept",),
    "make": ("made",),
    "run": ("ran",),
    "take": ("took", "taken"),
    "think": ("thought",),
}


@dataclass(frozen=True)
class Entry:
    expression: str
    meaning: str


@dataclass(frozen=True)
class Question:
    kind: str
    prompt: str
    answer: str
    reference: str


def entries_from(rows):
    entries = []
    for expression, text in rows:
        if any(line.strip("* \t").casefold().startswith(("comparison:", "difference:", "main difference:"))
               for line in text.splitlines()):
            continue
        match = EXAMPLE.search(text)
        definition = text[:match.start()].strip() if match else text.strip()
        lines = [line.strip(" *") for line in definition.splitlines() if line.strip(" *")]
        if lines and normalize(lines[0]) == normalize(expression):
            lines.pop(0)
        if lines:
            meaning = " ".join(lines).replace("**", "")
            entries.append(Entry(expression, meaning))
    return entries


def expression_pattern(expression):
    first, *rest = normalize(expression).split()
    forms = {first, first + "s", first + "es", first + "ed", first + "ing", *IRREGULAR_FORMS.get(first, ())}
    if first.endswith("e"):
        forms.update((first + "d", first[:-1] + "ing"))
    if first.endswith("y"):
        forms.update((first[:-1] + "ies", first[:-1] + "ied"))
    if len(first) >= 3 and first[-2] in "aeiou" and first[-1].isalpha():
        forms.update((first + first[-1] + "ed", first + first[-1] + "ing"))
    head = "|".join(map(re.escape, sorted(forms, key=lambda form: (-len(form), form))))
    tail = "".join(r"\s+" + re.escape(word) for word in rest)
    if len(rest) == 1 and rest[0] in {"apart", "away", "back", "down", "in", "off", "on", "out", "over", "through", "up"}:
        tail = r"(?:\s+(?:it|them|me|him|her|us|you))?" + tail
    return re.compile(rf"(?<!\w)(?:{head}){tail}(?!\w)", re.IGNORECASE)


def definition_clue(entry):
    headword = re.escape(entry.expression)
    return re.sub(
        rf"^(?:[0-9]+\.\s*)?{headword}(?:\s+\([^)]+\))?"
        r"\s*[:—–-]\s*",
        "",
        entry.meaning,
        count=1,
        flags=re.IGNORECASE,
    )


def question_bank(entries):
    cards = []
    true_false = []
    multiple = []
    for entry in entries:
        cards.append((entry.expression, Question(
            "Flashcard", f"What does this expression mean?\n{entry.expression}", "", entry.meaning,
        )))
        pattern = expression_pattern(entry.expression)
        meaning = definition_clue(entry)
        others = [other for other in entries if other != entry and other.meaning != entry.meaning]

        # Do not use a definition that repeats its own headword as a clue.
        wrong = []
        for other in others:
            clue = definition_clue(other)
            if clue and not pattern.search(clue) and not expression_pattern(other.expression).search(clue):
                wrong.append(clue)
        if meaning and not pattern.search(meaning):
            correct = not wrong or random.choice((True, False))
            clue = meaning if correct else random.choice(wrong)
            true_false.append((entry.expression, Question(
                "O/X", f"Does this definition match?\n{entry.expression}\n{clue}",
                "o" if correct else "x", entry.meaning,
            )))
            distinct = list({other.meaning: other for other in others}.values())
            if len(distinct) >= 3:
                options = random.sample(distinct, 3) + [entry]
                random.shuffle(options)
                choices = "\n".join(f"{i}. {option.expression}" for i, option in enumerate(options, 1))
                multiple.append((entry.expression, Question(
                    "Multiple choice", f"Which expression matches?\n{meaning}\n{choices}",
                    str(options.index(entry) + 1), entry.expression,
                )))

    return cards, true_false, multiple


def questions(entries):
    previous = None
    alternate = len(entries) > 1
    while entries:
        groups = question_bank(entries)
        for group in groups:
            random.shuffle(group)
        remaining = sum(map(len, groups))
        while remaining:
            made_progress = False
            for group in groups:
                index = next(
                    (i for i, (expression, _) in enumerate(group) if not alternate or expression != previous),
                    None,
                )
                if index is None:
                    continue
                previous, question = group.pop(index)
                remaining -= 1
                made_progress = True
                yield question
            if not made_progress:
                # Start a fresh round when the leftovers all use the last expression.
                break


async def practice(entries, ask, emit, show_question):
    """Keep five upcoming questions ready from saved entries."""
    source = questions(entries)
    upcoming = deque(next(source) for _ in range(5))
    score = graded = number = 0
    while True:
        question = upcoming.popleft()
        upcoming.append(next(source))
        number += 1
        show_question(question, number)
        keys, hint = {
            "O/X": ("ox", "O True   X False"),
            "Multiple choice": ("1234", "1–4 Choose"),
        }.get(question.kind, ("", "Enter Reveal answer"))
        while True:
            answer = normalize(await ask(keys, hint))
            if answer in {"/stop", "/exit"}:
                emit(f"Score: {score}/{graded}" if graded else "Practice ended.", role="summary")
                return answer == "/exit"
            if not question.answer:
                if answer:
                    continue
                emit(question.reference, role="answer")
                break
            if answer not in keys or len(answer) != 1:
                continue
            correct = answer == question.answer
            graded += 1
            score += correct
            label = "Correct" if correct else "Incorrect"
            emit(f"{label} · {question.answer.upper()}\n{question.reference}",
                 role="correct" if correct else "incorrect")
            break

        while True:
            confirmation = normalize(await ask("", "Enter Next question"))
            if confirmation in {"/stop", "/exit"}:
                emit(f"Score: {score}/{graded}" if graded else "Practice ended.", role="summary")
                return confirmation == "/exit"
            if not confirmation:
                break
