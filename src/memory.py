import json
import logging
from pathlib import Path
from typing import List, Dict, Any

from src.config import settings

logger = logging.getLogger(__name__)

class MemoryManager:
    def __init__(self):
        self.cache_dir = settings.CACHE_DIR
        self.session_memory: List[Dict[str, str]] = []

    def add_message(self, role: str, content: str):
        """Add a message to the session memory."""
        self.session_memory.append({"role": role, "content": content})

    def get_session_history(self) -> List[Dict[str, str]]:
        """Retrieve the current session history."""
        return self.session_memory

    def clear_session(self):
        """Clear the chat session memory."""
        self.session_memory = []

    def update_memory(self, message: str, answer: str, retrieval_result: Dict[str, Any]) -> List[Dict[str, str]]:
        """Update session memory with user message, final answer, and retrieval result context."""
        self.add_message("user", message)
        
        # We optionally append citation metadata to the memory if needed.
        # For now, just store the raw answer text.
        self.add_message("assistant", answer)
        
        return self.session_memory

    def get_scratchpad(self, file_hash: str) -> Dict[str, Any]:
        """Load book-specific scratchpad memory."""
        path = self.cache_dir / f"{file_hash}_scratchpad.json"
        if path.exists():
            with open(path, "r") as f:
                return json.load(f)
        return {}

    def update_scratchpad(self, file_hash: str, data: Dict[str, Any]):
        """Save/update book-specific scratchpad memory."""
        path = self.cache_dir / f"{file_hash}_scratchpad.json"
        current_data = self.get_scratchpad(file_hash)
        current_data.update(data)
        
        with open(path, "w") as f:
            json.dump(current_data, f, indent=2)

    def delete_book_memory(self, file_hash: str):
        """Delete book-specific scratchpad memory."""
        path = self.cache_dir / f"{file_hash}_scratchpad.json"
        if path.exists():
            try:
                path.unlink()
                logger.info(f"Deleted scratchpad memory for {file_hash}")
            except Exception as e:
                logger.error(f"Error deleting scratchpad memory for {file_hash}: {e}")
