import asyncio
from itertools import islice

from vocab.quiz import entries_from, practice, questions


def test_builds_three_question_types_from_saved_definitions():
    entries = entries_from([
        (word, f"{meaning}\n\n**Example:** This is {word}.")
        for word, meaning in [
            ("quiet", "Making little noise."),
            ("ready", "Prepared to act."),
            ("careful", "Attentive to avoiding mistakes."),
            ("curious", "Eager to learn."),
        ]
    ])
    flash, true_false, multiple = islice(questions(entries), 3)
    assert [item.kind for item in (flash, true_false, multiple)] == [
        "Flashcard", "O/X", "Multiple choice",
    ]
    assert true_false.answer in {"o", "x"}
    assert multiple.answer in {"1", "2", "3", "4"}
    assert len(multiple.prompt.splitlines()) == 6


def test_reveal_only_cards_advance_without_affecting_score():
    async def scenario():
        entries = entries_from([("ready", "Prepared.\n**Example:** I am ready.")])
        answers = iter(("", "", "o", "", "", "/stop"))
        output = []

        async def ask(keys, hint):
            await asyncio.sleep(0)
            return next(answers)

        def emit(message, *, role=None):
            output.append(message)

        def show_question(question, number):
            output.append(question.kind)

        stopped = await asyncio.wait_for(practice(entries, ask, emit, show_question), timeout=1)
        assert not stopped
        assert any(item.startswith("O/X") for item in output)
        assert output.count("Flashcard") == 2
        assert output[-1] == "Score: 1/1"

    asyncio.run(scenario())


def test_question_clues_skip_leaked_headwords():
    from vocab.quiz import Entry, question_bank

    entries = [
        Entry("break off", "They broke the talks off when they suddenly ended them, so they broke off the talks."),
        Entry("quiet", "Making little noise."),
        Entry("ready", "Prepared to act."),
        Entry("curious", "Eager to learn."),
    ]
    _, true_false, multiple = question_bank(entries)
    assert not any(expression == "break off" for expression, _ in true_false + multiple)


def test_quiz_waits_for_confirmation_before_displaying_next_question():
    async def scenario():
        entries = entries_from([("ready", "Prepared.\n**Example:** I am ready.")])
        events = []
        replies = iter(("", "", "o", "/stop"))

        async def ask(keys, hint):
            events.append(hint)
            return next(replies)

        def emit(message, *, role=None):
            events.append(role)

        def show_question(question, number):
            events.append(question.kind)

        assert not await practice(entries, ask, emit, show_question)
        assert events == [
            "Flashcard", "Enter Reveal answer", "answer", "Enter Next question",
            "O/X", "O True   X False", "correct", "Enter Next question", "summary",
        ]

    asyncio.run(scenario())
