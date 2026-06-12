import logging
import requests
from typing import Dict, Any
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

from src.config import settings

logger = logging.getLogger(__name__)

class MetadataExtractor:
    def __init__(self):
        self.llm = ChatOpenAI(
            model=settings.GENERATION_MODEL, 
            base_url=settings.LLM_BASE_URL,
            api_key=settings.LLM_API_KEY,
            temperature=0.1
        )

    def fetch_google_books_metadata(self, title: str, author: str = "") -> Dict[str, Any]:
        """Fetch metadata from Google Books API if possible."""
        try:
            query = f"intitle:{title}"
            if author:
                query += f"+inauthor:{author}"
            
            url = f"https://www.googleapis.com/books/v1/volumes?q={query}&maxResults=1"
            response = requests.get(url, timeout=5)
            if response.status_code == 200:
                data = response.json()
                if "items" in data and len(data["items"]) > 0:
                    volume_info = data["items"][0]["volumeInfo"]
                    return {
                        "title": volume_info.get("title", ""),
                        "authors": volume_info.get("authors", []),
                        "description": volume_info.get("description", ""),
                        "categories": volume_info.get("categories", []),
                        "publishedDate": volume_info.get("publishedDate", "")
                    }
        except Exception as e:
            logger.warning(f"Failed to fetch Google Books metadata: {e}")
        return {}

    def extract_metadata_via_llm(self, first_pages_text: str) -> Dict[str, Any]:
        """Use LLM to infer librarian-style metadata and preload model into memory."""
        prompt = PromptTemplate.from_template(
            "Analyze the following text from the first pages of a document and extract metadata.\n"
            "Respond ONLY with a valid JSON object containing the keys: "
            "title, author, summary, tags (list of strings), book_type (e.g., textbook, novel, research paper), language.\n\n"
            "Text:\n{text}\n\nJSON:"
        )
        
        try:
            truncated_text = first_pages_text[:3000]
            chain = prompt | self.llm
            response = chain.invoke({"text": truncated_text})
            
            import json
            import re
            json_str = response.content.strip() if hasattr(response, "content") else str(response).strip()
            match = re.search(r"```(?:json)?\s*(.*?)\s*```", json_str, re.DOTALL)
            if match:
                json_str = match.group(1)
            else:
                # Fallback to find the first { and last }
                start = json_str.find('{')
                end = json_str.rfind('}')
                if start != -1 and end != -1:
                    json_str = json_str[start:end+1]
                
            return json.loads(json_str)
        except Exception as e:
            logger.error(f"Failed to extract metadata via LLM: {e}")
            return {
                "title": "Unknown",
                "author": "Unknown",
                "summary": "Metadata extraction failed.",
                "tags": [],
                "book_type": "Unknown",
                "language": "unknown"
            }

    def process_metadata(self, extraction_result: dict) -> dict:
        """Combine raw extraction data, language detection, Google Books and LLM inference."""
        first_pages_text = "\n".join([p["text"] for p in extraction_result["pages"][:5]])
        
        llm_metadata = self.extract_metadata_via_llm(first_pages_text)
        language = llm_metadata.get("language", "unknown")
        
        title = extraction_result.get("pdf_title") or llm_metadata.get("title", "Unknown")
        author = extraction_result.get("pdf_author") or llm_metadata.get("author", "Unknown")
        if isinstance(author, list) and author:
            author = author[0]
            
        gb_metadata = {}
        if title and title != extraction_result.get("filename") and title != "Unknown":
            gb_metadata = self.fetch_google_books_metadata(title, author if author != "Unknown" else "")

        # Merge
        metadata = {
            "file_hash": extraction_result["file_hash"],
            "filename": extraction_result["filename"],
            "language": language,
            "total_pages": extraction_result["total_pages"],
            "ocr_pages": extraction_result.get("ocr_pages", 0),
            "extraction_quality": extraction_result.get("extraction_quality", 1.0),
            "title": gb_metadata.get("title") or title,
            "author": gb_metadata.get("authors", [author])[0] if gb_metadata.get("authors") else author,
            "summary": gb_metadata.get("description") or llm_metadata.get("summary", "No summary available."),
            "tags": list(set(gb_metadata.get("categories", []) + llm_metadata.get("tags", []))),
            "book_type": llm_metadata.get("book_type", "Unknown")
        }
        
        return metadata
