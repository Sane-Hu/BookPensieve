from langchain_core.messages import AIMessage, HumanMessage

from src.generation import _format_contexts, _format_history_messages
from src.retrieval import _strip_thinking


def test_strip_thinking_removes_reasoning_blocks():
    assert _strip_thinking("<think>hidden</think> answer") == "answer"
    assert _strip_thinking("plain answer") == "plain answer"


def test_format_history_messages_maps_roles_and_limits_history():
    history = [
        {"role": "user", "content": "zero"},
        {"role": "assistant", "content": "one"},
        {"role": "user", "content": "two"},
        {"role": "assistant", "content": "three"},
        {"role": "user", "content": "four"},
        {"role": "assistant", "content": "five"},
        {"role": "user", "content": "six"},
    ]

    messages = _format_history_messages(history)

    assert len(messages) == 6
    assert isinstance(messages[0], AIMessage)
    assert messages[0].content == "one"
    assert isinstance(messages[-1], HumanMessage)
    assert messages[-1].content == "six"
    assert _format_history_messages([]) == []


def test_format_contexts_includes_section_when_known():
    contexts = [
        {
            "text": "Alpha",
            "metadata": {"page_num": 1, "section_title": "Unknown"},
        },
        {
            "text": "Beta",
            "metadata": {"page_num": 2, "section_title": "Chapter 1"},
        },
    ]

    formatted = _format_contexts(contexts)

    assert "[Citation 1, Page 1]:\nAlpha" in formatted
    assert "[Citation 2, Chapter 1, Page 2]:\nBeta" in formatted
