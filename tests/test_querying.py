import asyncio
import json

from langchain_core.language_models.fake_chat_models import FakeListChatModel

import src.querying as querying


def _make_router(monkeypatch, response_content: str) -> querying.QueryRouter:
    monkeypatch.setattr(
        querying,
        "ChatOpenAI",
        lambda **_: FakeListChatModel(responses=[response_content]),
    )
    return querying.QueryRouter()


def test_query_router_parses_plan(monkeypatch):
    response = json.dumps(
        {
            "intent": "fact_lookup",
            "search_query": "speed of light",
            "retrieval_strategy": "dense",
            "answer_mode": "concise",
            "citation_requirements": "strict",
        }
    )
    router = _make_router(monkeypatch, response)

    result = asyncio.run(router.aroute_query("What is the speed of light?", {}))

    assert result["intent"] == "fact_lookup"
    assert result["search_query"] == "speed of light"
    assert result["retrieval_strategy"] == "dense"
    assert result["answer_mode"] == "concise"
    assert result["citation_requirements"] == "strict"


def test_query_router_resolves_pronoun_with_history(monkeypatch):
    response = json.dumps(
        {
            "intent": "fact_lookup",
            "search_query": "Albert Einstein birthplace",
            "retrieval_strategy": "dense",
            "answer_mode": "concise",
            "citation_requirements": "strict",
        }
    )
    router = _make_router(monkeypatch, response)
    history = [
        {"role": "user", "content": "Tell me about Albert Einstein."},
        {
            "role": "assistant",
            "content": "Albert Einstein was a famous theoretical physicist.",
        },
    ]

    result = asyncio.run(
        router.aroute_query("Where was he born?", {}, chat_history=history)
    )

    assert result["intent"] == "fact_lookup"
    assert "einstein" in result["search_query"].lower()


def test_query_router_falls_back_on_unparseable_response(monkeypatch):
    router = _make_router(monkeypatch, "not valid json at all")

    result = asyncio.run(router.aroute_query("Hello", {}))

    assert result == {
        "intent": "general_chat",
        "search_query": "Hello",
        "retrieval_strategy": "none",
        "answer_mode": "concise",
        "citation_requirements": "none",
    }
