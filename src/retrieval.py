import logging
import re
from typing import Dict, Any
from langchain_chroma import Chroma
import chromadb
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import PromptTemplate

from src.config import settings

logger = logging.getLogger(__name__)


def _strip_thinking(text: str) -> str:
    """Strip <think>...</think> blocks emitted by reasoning models (Gemma4, Qwen3)."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


class DocumentRetriever:
    def __init__(self):
        self.embeddings = OpenAIEmbeddings(
            model=settings.EMBEDDING_MODEL,
            base_url=settings.LLM_BASE_URL,
            api_key=settings.LLM_API_KEY,
            check_embedding_ctx_length=False,
        )
        self.chroma_client = chromadb.PersistentClient(path=str(settings.CHROMA_DIR))
        self.vector_store = Chroma(
            client=self.chroma_client,
            collection_name="bookpensieve",
            embedding_function=self.embeddings,
        )
        self.llm = ChatOpenAI(
            model=settings.GENERATION_MODEL,
            base_url=settings.LLM_BASE_URL,
            api_key=settings.LLM_API_KEY,
            temperature=0.0,
        )

    async def avalidate_context(self, query: str, contexts: list) -> str:
        """
        Ask the LLM whether the retrieved chunks are relevant to the query.
        Returns "success" or "low_confidence".
        """
        if not contexts:
            return "no_results"

        context_text = "\n\n".join(
            f"Chunk: {c['text']}" for c in contexts[:3]
        )
        prompt = PromptTemplate.from_template(
            "Does the provided context contain information relevant to answering the query?\n"
            "Reply with exactly one word: YES or NO.\n\n"
            "Query: {query}\n\nContext: {context}\n\nAnswer:"
        )

        chain = prompt | self.llm
        # We intentionally DO NOT catch LLM exceptions here to adhere to "Never fail silently".
        response = await chain.ainvoke({"query": query, "context": context_text})
        
        content = _strip_thinking(response.content).upper()
        return "success" if "YES" in content else "low_confidence"

    async def aretrieve(
        self, query_plan: Dict[str, Any], file_hash: str = None
    ) -> Dict[str, Any]:
        """
        Retrieve relevant context chunks from ChromaDB using LangChain's retriever.

        Returns a dict with keys:
            status  : "success" | "low_confidence" | "no_results" | "no_retrieval_needed"
            contexts: list of {"text": str, "metadata": dict}
        """
        search_query = query_plan.get("search_query", "")
        intent = query_plan.get("intent", "general_chat")

        if intent == "general_chat":
            return {"contexts": [], "status": "no_retrieval_needed"}

        k = 5
        if intent == "fact_lookup":
            k = 3
        elif intent == "study_mode":
            k = 7
        elif intent == "quote_lookup":
            k = 5

        search_kwargs: Dict[str, Any] = {"k": k}
        if file_hash:
            search_kwargs["filter"] = {"file_hash": file_hash}

        logger.info(
            f"Retrieving top {k} chunks for query: '{search_query}' "
            f"(hash={file_hash})"
        )

        retriever = self.vector_store.as_retriever(search_kwargs=search_kwargs)
        
        # We intentionally DO NOT catch ChromaDB exceptions here.
        # Database connection failures will bubble up to the UI.
        results = await retriever.ainvoke(search_query)

        if not results:
            logger.info("No chunks found in vector store for this query.")
            return {
                "contexts": [], 
                "status": "no_results",
                "missing_evidence_reason": "No semantically matching chunks found in the index for this query."
            }

        contexts = [
            {"text": doc.page_content, "metadata": doc.metadata}
            for doc in results
        ]

        status = await self.avalidate_context(search_query, contexts)
        return {"contexts": contexts, "status": status}
