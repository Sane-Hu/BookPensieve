import logging
import unittest
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from src.memory import MemoryManager
from src.querying import QueryRouter
from src.retrieval import DocumentRetriever

logger = logging.getLogger(__name__)

class TestBookPensieve(unittest.TestCase):
    
    def test_memory_manager_clear_session(self):
        """Test MemoryManager add_message and clear_session logic."""
        mem = MemoryManager()
        mem.add_message("user", "Hello")
        mem.add_message("assistant", "Hi there")
        
        history = mem.get_session_history()
        self.assertEqual(len(history), 2)
        
        mem.clear_session()
        self.assertEqual(len(mem.get_session_history()), 0)

    def test_memory_manager_update_memory(self):
        """Test update_memory adds correctly."""
        mem = MemoryManager()
        mem.update_memory("What's the summary?", "This is a summary.", {"contexts": []})
        
        history = mem.get_session_history()
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["role"], "user")
        self.assertEqual(history[1]["role"], "assistant")

    def test_metadata_json_fallback(self):
        """Test MetadataExtractor JSON fallback parsing (ignoring <think> blocks)."""
        from src.metadata import MetadataExtractor
        extractor = MetadataExtractor()
        
        class FakeResponse:
            content = (
                "<think>\nI need to extract the metadata.\n</think>\n"
                "```json\n"
                '{"title": "Test Book", "author": "Test Author", "summary": "Test summary", '
                '"tags": ["test"], "book_type": "novel", "language": "en"}\n'
                "```"
            )
            
        from langchain_core.runnables import Runnable
        class FakeLLM(Runnable):
            def invoke(self, inputs, config=None, **kwargs):
                return FakeResponse()
                
        extractor.llm = FakeLLM()
        
        result = extractor.extract_metadata_via_llm("Dummy text")
        
        self.assertEqual(result["title"], "Test Book")
        self.assertEqual(result["book_type"], "novel")
        self.assertEqual(result["language"], "en")

    @patch('src.retrieval.Chroma')
    def test_document_retriever_mock(self, mock_chroma):
        """Test DocumentRetriever handles no results gracefully."""
        retriever = DocumentRetriever()
        
        async def run_test():
            # Mock the invoke call to return empty
            retriever.vector_store = MagicMock()
            mock_as_retriever = MagicMock()
            mock_as_retriever.ainvoke = AsyncMock(return_value=[])
            retriever.vector_store.as_retriever.return_value = mock_as_retriever
            
            plan = {"intent": "fact_lookup", "search_query": "test"}
            result = await retriever.aretrieve(plan, "dummy_hash")
            self.assertEqual(result["status"], "no_results")
            self.assertEqual(result["contexts"], [])
            
        asyncio.run(run_test())

if __name__ == '__main__':
    unittest.main()
