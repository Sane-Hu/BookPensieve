import json
import logging
from collections.abc import AsyncIterator
from typing import Any, TypedDict

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from src.config import settings
from src.memory import MemoryManager
from src.querying import QueryRouter
from src.retrieval import DocumentRetriever

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# LangGraph State
# ---------------------------------------------------------------------------

class RAGState(TypedDict):
    query: str
    file_hash: str
    chat_history: list[Any]
    scratchpad: dict[str, Any]
    query_plan: dict[str, Any]
    retrieval_result: dict[str, Any]
    answer: str

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_PERSONA = (
    "You are BookPensieve, a knowledgeable, warm, and engaging librarian and reading assistant. "
    "You help the user explore literature, discuss ideas, and answer their questions gracefully. "
    "CRITICAL: Do NOT introduce yourself as an AI language model. Stay completely in character."
)

_QUOTE_LOOKUP_SYSTEM = (
    "Answer the user's question with an exact verbatim quote from the provided book excerpts. "
    "Do NOT paraphrase. If the quote is not in the context, politely state that you cannot find it. "
    "Cite the exact page number using [Page Y]."
)

_NO_CONTEXT_SYSTEM_STRICT = (
    "There is no direct evidence from the current book to answer this message. "
    "If the user is greeting you, greet them back warmly. "
    "If they are asking a question, you must politely note that the information is not in the specific text, "
    "and you are not permitted to use external general knowledge."
)

_NO_CONTEXT_SYSTEM_RELAXED = (
    "There is no direct evidence from the current book to answer this message. "
    "If the user is greeting you, greet them back warmly. "
    "If they are asking a question, answer using your general knowledge and politely note "
    "that your answer comes from general knowledge, not the specific text."
)

_FACT_LOOKUP_SYSTEM = (
    "Answer the user's question concisely using ONLY the provided book excerpts. "
    "If the answer is not in the context, say so honestly — do not hallucinate. "
    "Cite sources inline using [Section X, Page Y] format (or just [Page Y] if section is unknown)."
)

_SUMMARY_SYSTEM = (
    "Provide a broad overview, summary, or thematic explanation based ONLY on the provided book excerpts. "
    "Weave the information into an engaging narrative."
)

_STUDY_MODE_SYSTEM = (
    "Provide a deep educational breakdown, analysis, or Socratic questions based ONLY on the provided book excerpts. "
    "Encourage the user to think critically."
)

_EXTERNAL_CONTEXT_ADDENDUM = (
    "\n\nYou are permitted to use your external general knowledge to supplement the book excerpts, "
    "but you MUST explicitly label any external facts with [External Knowledge]."
)

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _format_history_messages(chat_history: list[dict[str, str]]) -> list[Any]:
    messages = []
    if not chat_history:
        return messages
    for msg in chat_history[-6:]:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "user":
            messages.append(HumanMessage(content=content))
        else:
            messages.append(AIMessage(content=content))
    return messages

def _format_contexts(contexts: list) -> str:
    parts = []
    for idx, ctx in enumerate(contexts):
        page = ctx.get("metadata", {}).get("page_num", "?")
        section = ctx.get("metadata", {}).get("section_title", "")
        if not section or section in ("Unknown", "Unknown Section"):
            parts.append(f"[Citation {idx + 1}, Page {page}]:\n{ctx['text']}")
        else:
            parts.append(f"[Citation {idx + 1}, {section}, Page {page}]:\n{ctx['text']}")
    return "\n\n".join(parts)

# ---------------------------------------------------------------------------
# RAGOrchestrator
# ---------------------------------------------------------------------------

class RAGOrchestrator:
    def __init__(self):
        self.router = QueryRouter()
        self.retriever = DocumentRetriever()
        self.memory_manager = MemoryManager()
        self.llm = ChatOpenAI(
            model=settings.GENERATION_MODEL,
            base_url=settings.LLM_BASE_URL,
            api_key=settings.LLM_API_KEY,
            temperature=0.3,
            streaming=True,
        )
        self.graph = self._build_graph()

    # -----------------------------------------------------------------------
    # LangGraph Nodes
    # -----------------------------------------------------------------------

    async def _node_route(self, state: RAGState) -> RAGState:
        # Load scratchpad here
        scratchpad = self.memory_manager.get_scratchpad(state["file_hash"])

        meta_file = settings.PROCESSED_DIR / f"{state['file_hash']}_meta.json"
        metadata = {}
        if meta_file.exists():
            try:
                with open(meta_file, encoding="utf-8") as f:
                    metadata = json.load(f)
            except (OSError, json.JSONDecodeError) as e:
                logger.warning(f"Could not read metadata for {state['file_hash']}: {e}")

        if not scratchpad and metadata:
            # Lazy initialize scratchpad with summary
            scratchpad = {"summary": metadata.get("summary", "No summary.")}
            self.memory_manager.update_scratchpad(state["file_hash"], scratchpad)

        plan = await self.router.aroute_query(
            state["query"],
            metadata,
            [{"role": "user" if isinstance(m, HumanMessage) else "assistant", "content": str(m.content)} for m in state["chat_history"]]
        )
        return {"query_plan": plan, "scratchpad": scratchpad}

    async def _node_retrieve(self, state: RAGState) -> RAGState:
        res = await self.retriever.aretrieve(state.get("query_plan", {}), file_hash=state["file_hash"])
        return {"retrieval_result": res}

    async def _node_generate(self, state: RAGState) -> RAGState:
        query = state["query"]
        retrieval_result = state.get("retrieval_result", {})
        intent = state.get("query_plan", {}).get("intent", "general_chat")
        scratchpad = state.get("scratchpad", {})

        status = retrieval_result.get("status", "no_results")
        contexts = retrieval_result.get("contexts", [])

        # Choose system prompt based on intent
        if status in ("no_results", "no_retrieval_needed") or not contexts:
            system_instruction = _NO_CONTEXT_SYSTEM_RELAXED if settings.EXTERNAL_CONTEXT_ENABLED else _NO_CONTEXT_SYSTEM_STRICT
            context_str = ""
        else:
            if intent == "study_mode":
                system_instruction = _STUDY_MODE_SYSTEM
            elif intent == "summary":
                system_instruction = _SUMMARY_SYSTEM
            elif intent == "quote_lookup":
                system_instruction = _QUOTE_LOOKUP_SYSTEM
            else:
                system_instruction = _FACT_LOOKUP_SYSTEM

            if settings.EXTERNAL_CONTEXT_ENABLED:
                system_instruction += _EXTERNAL_CONTEXT_ADDENDUM

            low_conf = (
                "WARNING: Retrieved context has low relevance. Note the book may not cover this topic well.\n\n"
                if status == "low_confidence" else ""
            )
            context_str = f"{low_conf}Context:\n{_format_contexts(contexts)}\n\n"

        if scratchpad:
            scratchpad_str = f"Book Scratchpad (Global Artifacts):\n{json.dumps(scratchpad, indent=2)}\n\n"
        else:
            scratchpad_str = ""

        prompt = ChatPromptTemplate.from_messages([
            ("system", f"{_PERSONA}\n\n{system_instruction}\n\n{{scratchpad_str}}"),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{context_str}User: {query}")
        ])

        chain = prompt | self.llm.with_config({"run_name": "generator_llm"}) | StrOutputParser()

        answer = ""
        async for chunk in chain.astream({
            "history": state["chat_history"],
            "query": query,
            "context_str": context_str,
            "scratchpad_str": scratchpad_str
        }):
            answer += chunk

        return {"answer": answer}

    def _build_graph(self):
        workflow = StateGraph(RAGState)
        workflow.add_node("route", self._node_route)
        workflow.add_node("retrieve", self._node_retrieve)
        workflow.add_node("generate", self._node_generate)
        workflow.add_edge(START, "route")
        workflow.add_edge("route", "retrieve")
        workflow.add_edge("retrieve", "generate")
        workflow.add_edge("generate", END)
        return workflow.compile()

    # -----------------------------------------------------------------------
    # Async streaming path
    # -----------------------------------------------------------------------

    async def astream_answer(
        self,
        query: str,
        file_hash: str,
        memory_state: list[dict[str, str]],
    ) -> AsyncIterator[str]:
        """
        True LangGraph native token-streaming pipeline.
        Yields SSE-formatted strings.
        """
        state = {
            "query": query,
            "file_hash": file_hash,
            "chat_history": _format_history_messages(memory_state),
            "query_plan": {},
            "retrieval_result": {},
            "scratchpad": {},
            "answer": "",
        }

        try:
            async for event in self.graph.astream_events(state, version="v2"):
                kind = event["event"]

                # Bubble up low confidence UI warning
                if kind == "on_chain_end" and event.get("name") == "retrieve":
                    data = event.get("data", {}).get("output", {})
                    if data and isinstance(data, dict):
                        res = data.get("retrieval_result", {})
                        if res.get("status") == "low_confidence":
                            yield "event: warning\ndata: low_confidence\n\n"

                if kind == "on_chat_model_stream" and event.get("name") == "generator_llm":
                    chunk = event["data"]["chunk"]
                    if chunk and chunk.content:
                        safe = chunk.content.replace("\n", "\\n")
                        yield f"data: {safe}\n\n"
        except Exception as e:
            logger.error(f"Streaming generation error: {e}")
            err_str = str(e)
            if "not_found_error" in err_str or "not found" in err_str:
                msg = (
                    f"⚠️ Model '{settings.GENERATION_MODEL}' was not found on your LLM server. "
                    "Fix: update the model name in the Settings bar."
                )
            elif "Connection" in err_str or "ConnectError" in err_str:
                msg = (
                    f"⚠️ Could not connect to the LLM server at {settings.LLM_BASE_URL} or ChromaDB. "
                    "Check if 'ollama serve' or LM Studio is running, and if the DB is healthy."
                )
            else:
                msg = f"⚠️ Generation error: {err_str}"
            yield f"data: {msg.replace(chr(10), '\\n')}\n\n"

        yield "data: [DONE]\n\n"
