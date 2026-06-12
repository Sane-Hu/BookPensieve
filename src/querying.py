import json
import logging
import re
from typing import Dict, Any, List
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field
from langchain_core.output_parsers import PydanticOutputParser

from src.config import settings

logger = logging.getLogger(__name__)

class QueryPlan(BaseModel):
    intent: str = Field(description="One of: [fact_lookup, summary, study_mode, quote_lookup, general_chat]")
    search_query: str = Field(description="A normalized search query optimized for vector search")
    retrieval_strategy: str = Field(description="Search strategy to employ, e.g., 'dense', 'hybrid', or 'none'", default="dense")
    answer_mode: str = Field(description="Mode for generation, e.g., 'concise', 'detailed', or 'socratic'", default="concise")
    citation_requirements: str = Field(description="Level of citation strictness: 'strict', 'relaxed', or 'none'", default="strict")

class QueryRouter:
    def __init__(self):
        self.llm = ChatOpenAI(
            model=settings.GENERATION_MODEL, 
            base_url=settings.LLM_BASE_URL,
            api_key=settings.LLM_API_KEY,
            temperature=0.0
        )
        self.parser = PydanticOutputParser(pydantic_object=QueryPlan)

    async def aroute_query(self, query: str, metadata: dict, chat_history: List[Dict[str, str]] = None) -> Dict[str, Any]:
        """Determine intent and strategy for a query, considering chat history and book context."""
        
        history_text = ""
        if chat_history:
            # Only take the last 4 messages for context
            recent = chat_history[-4:]
            for msg in recent:
                history_text += f"{msg['role'].capitalize()}: {msg['content']}\n"

        book_context = f"Book Title: {metadata.get('title', 'Unknown')}\nBook Type: {metadata.get('book_type', 'Unknown')}\nSummary: {metadata.get('summary', 'Unknown')}\n"

        prompt = PromptTemplate(
            template="You are the cognitive router for BookPensieve, an advanced reading assistant.\n"
            "{format_instructions}\n\n"
            "Analyze the user query. If it uses pronouns (he, she, it) or refers to a previous topic, resolve them using the Chat History.\n"
            "Use the Book Context to understand what the book is about, helping you accurately determine the user's intent.\n"
            "Classify the intent into EXACTLY ONE of the following categories:\n"
            "- fact_lookup: The user is asking for a specific detail, character, or event from the book.\n"
            "- summary: The user wants a broad overview, summary, or thematic explanation of a section or the whole book.\n"
            "- study_mode: The user is asking for an analysis, quiz, or deeper educational breakdown.\n"
            "- quote_lookup: The user is searching for a specific quote or passage.\n"
            "- general_chat: The user is greeting you, thanking you, or asking a general question entirely unrelated to the book's contents.\n\n"
            "Based on the intent, provide a normalized `search_query` optimized for vector similarity search. Strip out conversational filler. If the intent is general_chat, just return the user's original query.\n"
            "Also provide `retrieval_strategy`, `answer_mode`, and `citation_requirements` as requested.\n\n"
            "Book Context:\n{book_context}\n\n"
            "Chat History:\n{history}\n\n"
            "Query: {query}\n\n",
            input_variables=["query", "history", "book_context"],
            partial_variables={"format_instructions": self.parser.get_format_instructions()}
        )
        
        chain = prompt | self.llm
        
        # We intentionally do not catch LLM exceptions here to adhere to "Never fail silently".
        # Connection errors will bubble up to the SSE generator.
        response = await chain.ainvoke({
            "query": query, 
            "history": history_text if history_text else "None",
            "book_context": book_context
        })
        
        # Try strict Pydantic parsing first
        try:
            plan = self.parser.parse(response.content)
            return plan.model_dump()
        except Exception as parse_err:
            logger.debug(f"Pydantic parsing failed: {parse_err}. Attempting regex fallback.")
            
        # Regex fallback
        json_str = response.content.strip()
        match = re.search(r"```(?:json)?\s*(.*?)\s*```", json_str, re.DOTALL)
        if match:
            json_str = match.group(1)
        else:
            # find the first { and last }
            start = json_str.find('{')
            end = json_str.rfind('}')
            if start != -1 and end != -1:
                json_str = json_str[start:end+1]
                
        try:
            plan = json.loads(json_str)
            return {
                "intent": plan.get("intent", "general_chat"),
                "search_query": plan.get("search_query", query),
                "retrieval_strategy": plan.get("retrieval_strategy", "dense"),
                "answer_mode": plan.get("answer_mode", "concise"),
                "citation_requirements": plan.get("citation_requirements", "strict")
            }
        except json.JSONDecodeError:
            logger.error("All JSON parsing strategies failed.")
            return {
                "intent": "general_chat", 
                "search_query": query,
                "retrieval_strategy": "none",
                "answer_mode": "concise",
                "citation_requirements": "none"
            }
