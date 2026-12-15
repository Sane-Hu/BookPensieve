from src.memory import MemoryManager


def test_session_memory_lifecycle():
    manager = MemoryManager()

    manager.add_message("user", "Hello")
    manager.update_memory("Question", "Answer", {})

    history = manager.get_session_history()
    assert [message["role"] for message in history] == [
        "user",
        "user",
        "assistant",
    ]

    manager.clear_session()
    assert manager.get_session_history() == []


def test_scratchpad_round_trip_and_delete(tmp_path):
    manager = MemoryManager()
    manager.cache_dir = tmp_path

    assert manager.get_scratchpad("abc") == {}

    manager.update_scratchpad("abc", {"summary": "First"})
    manager.update_scratchpad("abc", {"theme": "Second"})
    assert manager.get_scratchpad("abc") == {
        "summary": "First",
        "theme": "Second",
    }

    manager.delete_book_memory("abc")
    assert manager.get_scratchpad("abc") == {}


def test_scratchpad_handles_corrupt_json(tmp_path):
    manager = MemoryManager()
    manager.cache_dir = tmp_path
    (tmp_path / "broken_scratchpad.json").write_text("{not json", encoding="utf-8")

    assert manager.get_scratchpad("broken") == {}
