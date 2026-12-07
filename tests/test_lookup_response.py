from vocab.inference import format_lookup_response


def test_examples_follow_their_numbered_meanings():
    response = (
        "Comparison: One refers to pieces, the other to an activity.\n"
        "Meaning 1: To separate into pieces.\n"
        "Meaning 2: To end an activity.\n"
        "Example 2: They broke off the talks.\n"
        "Example 1: The toy broke apart."
    )
    body = format_lookup_response(response)
    assert body.split("\n\n") == [
        "**Comparison:** One refers to pieces, the other to an activity.",
        "**1.** To separate into pieces.",
        "**Example:** The toy broke apart.",
        "**2.** To end an activity.",
        "**Example:** They broke off the talks.",
    ]


def test_inline_example_starts_on_its_own_line():
    assert format_lookup_response("To tolerate. **Example:** I put up with it.") == (
        "To tolerate.\n\n**Example:** I put up with it."
    )



def test_interleaved_examples_stay_under_their_local_meaning():
    body = format_lookup_response(
        "Meaning 1: To separate into pieces.\n"
        "Example 1: The toy broke apart.\n"
        "Meaning 2: To end an activity.\n"
        "Example 1: They broke off the talks.\n"
        "Correction: no correction needed"
    )
    assert body.split("\n\n") == [
        "**1.** To separate into pieces.",
        "**Example:** The toy broke apart.",
        "**2.** To end an activity.",
        "**Example:** They broke off the talks.",
    ]



def test_single_meaning_keeps_examples_even_if_model_numbers_them_separately():
    response = "Meaning 1: Raining heavily.\nExample 1: First sentence.\nExample 2: Second sentence."
    assert format_lookup_response(response).count("**Example:**") == 2


def test_ignores_spurious_trailing_difference_in_lookup():
    body = format_lookup_response(
        "**Meaning 1: Run through (phrasal verb)**\n"
        "— Review quickly.\n"
        "Example 1: Let's run through the slides.\n"
        "**Meaning 2: Go through (phrasal verb)**\n"
        "— Examine step by step.\n"
        "Example 2: We went through the contract.\n"
        "**Difference**\n"
        "— A quick review versus a detailed one.\n"
        "Meaning 3: An unrelated continuation."
    )
    assert "(phrasal verb)**" not in body
    assert body.endswith("**Example:** We went through the contract.")
    assert "Difference" not in body
    assert "unrelated continuation" not in body


def test_ignores_model_generated_follow_up_input_and_its_answer():
    text = (
        "Input: fill out\n"
        "Meaning 1: Complete a form.\n"
        "Example 1: Please fill out the application form.\n"
        "Input: break off/apart\n"
        "Meaning 1: Detach a part.\n"
        "Example 1: The branch broke off."
    )
    assert format_lookup_response(text) == (
        "Complete a form.\n\n**Example:** Please fill out the application form."
    )


def test_usage_heading_keeps_both_examples_in_the_same_sense():
    response = (
        "Meaning 1: Complete a form — Enter the required details.\n"
        "Example 1: I filled out the form.\n"
        "Example 1: Did you fill it out?\n"
        "Meaning 2: Become fuller — Grow larger.\n"
        "Example 2: His face filled out."
    )
    body = format_lookup_response(response)
    assert body.split("\n\n") == [
        "**Complete a form** — Enter the required details.",
        "**Example:** I filled out the form.",
        "**Example:** Did you fill it out?",
        "**Become fuller** — Grow larger.",
        "**Example:** His face filled out.",
    ]


def test_related_words_belong_to_their_sense_and_are_optional():
    body = format_lookup_response(
        "Meaning 1: To hesitate.\nExample 1: She was reluctant.\n"
        "Synonyms 1: hesitant, unwilling, hesitant, disinclined\nAntonyms 1: willing\n"
        "Meaning 2: A second sense.\nExample 2: A second example.\nAntonyms 2: None"
    )
    assert body.index("**Synonyms:** hesitant, unwilling") < body.index("A second sense.")
    assert body.count("**Antonyms:**") == 1
    assert "**Antonyms:** willing" in body
