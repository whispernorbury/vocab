from vocab.inference import split_correction
from vocab.spelling import correct_spelling


def test_obvious_spelling_and_valid_variant():
    assert correct_spelling("recieve") == "receive"
    assert correct_spelling("put up wiht") == "put up with"
    assert correct_spelling("colour") == "colour"


def test_reads_correction_separately_from_definition():
    assert split_correction("**Correction:** put up with\n\nTo tolerate.") == ("put up with", "To tolerate.")
    assert split_correction("A definition.\nExample: text") == (None, "A definition.\nExample: text")


def test_compound_idiom_correction_preserves_the_whole_expression():
    from vocab.spelling import correction_for_lookup

    assert correction_for_lookup("rainy dogs and cats") == "raining cats and dogs"
    assert correction_for_lookup("rainy days and cats") == "rainy days and cats"


def test_corrects_confusable_word_in_a_phrase_without_rewriting_comparison():
    from vocab.spelling import correction_for_lookup

    assert correction_for_lookup("run through vs go thorough") == "run through vs go through"
    assert correction_for_lookup("thorough review") == "thorough review"
    assert correction_for_lookup("break off/apart") == "break off/apart"


def test_rejects_a_model_answer_mislabeled_as_a_spelling_correction():
    from vocab.inference import is_spelling_correction

    assert is_spelling_correction("put up wit", "put up with")
    assert not is_spelling_correction(
        "How is break off different from break apart?",
        "Break off is actually the same as break apart.",
    )
