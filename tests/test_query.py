from vocab.query import lookup_terms


def test_extracts_saved_expressions_from_query_wording():
    assert lookup_terms("fill in vs fill out") == ("fill in", "fill out")
    assert lookup_terms("fill in/out") == ("fill in", "fill out")
    assert lookup_terms("How is fill in different from fill out?") == ("fill in", "fill out")
    assert lookup_terms("What's the meaning of fill out?") == ("fill out",)
    assert lookup_terms("What's going on?") == ("What's going on?",)


def test_accepts_in_context_model_terms_for_other_natural_questions():
    assert lookup_terms("Could you explain how bring up differs from bring about?",
                        ("bring up", "bring about")) == ("bring up", "bring about")
    assert lookup_terms("Could you explain the phrase bring up?",
                        ("unrelated",)) == ("Could you explain the phrase bring up?",)
