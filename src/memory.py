import json
import logging
from typing import Any

from src.config import settings
from src.storage import write_json_atomic

logger = logging.getLogger(__name__)


class MemoryManager:
    def __init__(self):
        self.cache_dir = settings.CACHE_DIR
        self.session_memory: list[dict[str, str]] = []

    def add_message(self, role: str, content: str):
        """Add a message to the session memory."""
        self.session_memory.append({"role": role, "content": content})

    def get_session_history(self) -> list[dict[str, str]]:
        """Retrieve the current session history."""
        return self.session_memory

    def clear_session(self):
        """Clear the chat session memory."""
        self.session_memory = []

    def update_memory(
        self, message: str, answer: str, retrieval_result: dict[str, Any]
    ) -> list[dict[str, str]]:
        """Update session memory with user message, final answer, and retrieval result context."""
        self.add_message("user", message)

        # We optionally append citation metadata to the memory if needed.
        # For now, just store the raw answer text.
        self.add_message("assistant", answer)

        return self.session_memory

    def get_scratchpad(self, file_hash: str) -> dict[str, Any]:
        """Load book-specific scratchpad memory."""
        path = self.cache_dir / f"{file_hash}_scratchpad.json"
        if not path.exists():
            return {}
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            logger.warning(f"Could not read scratchpad for {file_hash}: {e}")
            return {}
        return data if isinstance(data, dict) else {}

    def update_scratchpad(self, file_hash: str, data: dict[str, Any]):
        """Save/update book-specific scratchpad memory."""
        path = self.cache_dir / f"{file_hash}_scratchpad.json"
        current_data = self.get_scratchpad(file_hash)
        current_data.update(data)
        write_json_atomic(path, current_data)

    def delete_book_memory(self, file_hash: str):
        """Delete book-specific scratchpad memory."""
        path = self.cache_dir / f"{file_hash}_scratchpad.json"
        if path.exists():
            try:
                path.unlink()
                logger.info(f"Deleted scratchpad memory for {file_hash}")
            except OSError as e:
                logger.error(f"Error deleting scratchpad memory for {file_hash}: {e}")
