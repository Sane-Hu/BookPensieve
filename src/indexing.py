import logging
from typing import List, Dict, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
import chromadb

from src.config import settings

logger = logging.getLogger(__name__)


class DocumentIndexer:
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

    # ── Chunk-size strategy ──────────────────────────────────────────────────

    def _get_text_splitter(self, book_type: str) -> RecursiveCharacterTextSplitter:
        """Return a text splitter tuned to the document type."""
        book_type_lower = (book_type or "").lower()
        if any(t in book_type_lower for t in ["textbook", "academic", "technical", "manual", "reference"]):
            chunk_size, chunk_overlap = 600, 100
        elif any(t in book_type_lower for t in ["novel", "fiction", "narrative", "story", "memoir"]):
            chunk_size, chunk_overlap = 1200, 200
        elif any(t in book_type_lower for t in ["research", "paper", "journal", "article"]):
            chunk_size, chunk_overlap = 800, 150
        else:
            chunk_size, chunk_overlap = settings.CHUNK_SIZE, settings.CHUNK_OVERLAP

        logger.info(
            f"Adaptive chunking for book_type='{book_type}': "
            f"size={chunk_size}, overlap={chunk_overlap}"
        )
        return RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )

    # ── Status helpers ───────────────────────────────────────────────────────

    def get_chunk_count(self, file_hash: str) -> int:
        """Return the number of indexed chunks for a document."""
        try:
            results = self.vector_store.get(
                where={"file_hash": file_hash},
                include=[],          # ids only — no embeddings/documents needed
            )
            return len(results.get("ids", []))
        except Exception as e:
            logger.error(f"Error counting chunks for {file_hash}: {e}")
            return 0

    def is_indexed(self, file_hash: str) -> bool:
        """Return True if the document has at least one chunk in the store."""
        return self.get_chunk_count(file_hash) > 0

    # ── Deletion ─────────────────────────────────────────────────────────────

    def delete_document(self, file_hash: str) -> int:
        """Delete all indexed chunks for a document. Returns count deleted."""
        try:
            results = self.vector_store.get(
                where={"file_hash": file_hash},
                include=[],
            )
            ids = results.get("ids", [])
            if ids:
                self.vector_store.delete(ids=ids)
                logger.info(f"Deleted {len(ids)} chunks for {file_hash}")
            return len(ids)
        except Exception as e:
            logger.error(f"Error deleting chunks for {file_hash}: {e}")
            return 0

    # ── Indexing ─────────────────────────────────────────────────────────────

    def index_document(
        self,
        extraction_result: dict,
        metadata: dict,
        force: bool = False,
    ) -> int:
        """
        Chunk and embed a document into ChromaDB.

        Parameters
        ----------
        extraction_result : dict
            Output of DocumentIngester.process_pdf()
        metadata : dict
            Book metadata dict (from MetadataExtractor or fallback)
        force : bool
            If True, delete existing chunks first (re-index).
            If False (default), skip if already indexed.

        Returns
        -------
        int
            Number of chunks indexed (0 if skipped).
        """
        file_hash = extraction_result["file_hash"]

        if self.is_indexed(file_hash):
            if not force:
                logger.info(f"Document {file_hash[:12]}… already indexed. Skipping.")
                return 0
            logger.info(f"Force re-indexing {file_hash[:12]}… Deleting existing chunks…")
            self.delete_document(file_hash)

        book_type = metadata.get("book_type", "")
        text_splitter = self._get_text_splitter(book_type)
        logger.info(f"Indexing '{metadata.get('title', file_hash[:12])}' (type: {book_type})")

        texts: List[str] = []
        metadatas: List[Dict[str, Any]] = []

        current_section = "Unknown"

        for page in extraction_result.get("pages", []):
            page_text = page.get("text", "").strip()
            if not page_text:
                continue
                
            # Use structural headings from PyMuPDF get_toc()
            headings = page.get("headings", [])
            if headings:
                current_section = headings[-1].get("title", current_section)

            for chunk in text_splitter.split_text(page_text):
                used_ocr_flag = page.get("used_ocr", False)
                texts.append(chunk)
                metadatas.append(
                    {
                        "file_hash": file_hash,
                        "filename": extraction_result.get("filename", ""),
                        "title": metadata.get("title", ""),
                        "author": metadata.get("author", ""),
                        "page_num": page.get("page_num", 0),
                        "section_title": current_section,
                        "used_ocr": used_ocr_flag,
                        "modality": "text",
                        "confidence": 0.8 if used_ocr_flag else 1.0,
                    }
                )

        if not texts:
            logger.warning(f"No text chunks to index for {file_hash[:12]}…")
            return 0

        self.vector_store.add_texts(texts=texts, metadatas=metadatas)
        logger.info(f"Indexed {len(texts)} chunks for '{metadata.get('title', '?')}'")
        return len(texts)
