from contextlib import closing

from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document

from vocab.storage import Store
from vocab.terminal import SavedCompletion


def test_history_persists_across_sessions_and_deletes_every_variant(tmp_path):
    path = tmp_path / "history.sqlite3"
    with closing(Store(path)) as store:
        store.save("Put up with", "llama", "To tolerate.")
        store.save("put up with", "mlx", "To endure.")
    with closing(Store(path)) as store:
        assert store.recent() == ["Put up with"]
        assert store.get("  put UP with  ", "llama") == "To tolerate."
        assert store.get("Put up with", "mlx") == "To endure."
        assert store.delete("PUT UP WITH")
        assert store.recent() == []
        assert store.get("Put up with", "llama") is None
        assert store.get("Put up with", "mlx") is None


def test_completion_uses_saved_phrases_until_deleted(tmp_path):
    with closing(Store(tmp_path / "history.sqlite3")) as store:
        store.save("put up with", "mlx", "To tolerate.")
        store.save("meticulous", "mlx", "Careful.")
        completer = SavedCompletion(store)
        doc = Document("put u")
        matches = list(completer.get_completions(doc, CompleteEvent(text_inserted=True)))
        assert [(item.text, item.start_position) for item in matches] == [("put up with", -5)]
        store.delete("put up with")
        assert not list(completer.get_completions(doc, CompleteEvent(text_inserted=True)))


def test_completion_ignores_spaces_and_caps_candidates_at_six(tmp_path):
    with closing(Store(tmp_path / "history.sqlite3")) as store:
        for ending in ("with", "another", "an idea", "a shelf", "a sign", "a wall", "some money"):
            store.save("put up " + ending, "mlx", "Definition.")
        store.save("put up", "mlx", "Definition.")
        completer = SavedCompletion(store)
        matches = list(completer.get_completions(Document("pu t u p"), CompleteEvent(text_inserted=True)))
        assert len(matches) == 6
        assert all(item.text.startswith("put up") and item.start_position == -8 for item in matches)


def test_query_cache_remembers_expressions_without_caching_partial_definitions(tmp_path):
    with closing(Store(tmp_path / "history.sqlite3")) as store:
        terms = ("fill in", "fill out")
        store.save_query("fill in vs fill out", terms, "llama", "Comparison result.")
        assert set(store.recent()) == set(terms)
        assert store.get_query("FILL IN VS FILL OUT", "llama") == (terms, "Comparison result.")
        assert store.get("fill out", "llama") is None

        store.save_query("what does fill out mean?", ("fill out",), "llama", "Complete a form.")
        assert store.get("fill out", "llama") == "Complete a form."


def test_migrates_legacy_query_rows_without_losing_cached_answers(tmp_path):
    path = tmp_path / "history.sqlite3"
    with closing(Store(path)) as store:
        store.save("fill in", "llama", "Fill in the blanks.")
        store.save("fill in vs fill out", "legacy", "Old comparison.")
        store.save("break off/apart", "legacy", "Old shorthand comparison.")
        store.save("fill out meaning", "legacy", "Old lookup.")
        store.db.execute("PRAGMA user_version = 0")

    with closing(Store(path)) as store:
        assert set(store.recent()) == {"fill in", "fill out", "break off", "break apart"}
        assert store.get("fill in", "llama") == "Fill in the blanks."
        assert store.get_query("fill in vs fill out", "legacy") == (
            ("fill in", "fill out"), "Old comparison.",
        )
        assert store.get_query("fill out meaning", "legacy") == (("fill out",), "Old lookup.")
        assert store.get("fill out", "legacy") == "Old lookup."
