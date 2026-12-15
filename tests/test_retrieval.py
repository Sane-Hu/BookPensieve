import asyncio
from unittest.mock import AsyncMock, MagicMock

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from src.retrieval import DocumentRetriever


def test_aretrieve_general_chat_skips_search():
    retriever = DocumentRetriever.__new__(DocumentRetriever)
    retriever.vector_store = MagicMock()

    result = asyncio.run(
        retriever.aretrieve(
            {"intent": "general_chat", "search_query": "hi"}, "hash"
        )
    )

    assert result == {"contexts": [], "status": "no_retrieval_needed"}


def test_aretrieve_returns_no_results():
    retriever = DocumentRetriever.__new__(DocumentRetriever)
    retriever.vector_store = MagicMock()
    mock_retriever = MagicMock()
    mock_retriever.ainvoke = AsyncMock(return_value=[])
    retriever.vector_store.as_retriever.return_value = mock_retriever

    result = asyncio.run(
        retriever.aretrieve(
            {"intent": "fact_lookup", "search_query": "test"}, "hash"
        )
    )

    assert result["status"] == "no_results"
    assert result["contexts"] == []


def test_avalidate_context_handles_yes_and_no():
    retriever = DocumentRetriever.__new__(DocumentRetriever)
    contexts = [{"text": "relevant text"}]

    retriever.llm = FakeListChatModel(responses=["YES"])
    assert asyncio.run(retriever.avalidate_context("q", contexts)) == "success"

    retriever.llm = FakeListChatModel(responses=["NO"])
    assert (
        asyncio.run(retriever.avalidate_context("q", contexts))
        == "low_confidence"
    )
