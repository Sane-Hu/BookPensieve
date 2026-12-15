import hashlib
import io
import json
import logging
from pathlib import Path

import fitz  # PyMuPDF
import pytesseract
from PIL import Image

from src.config import settings
from src.storage import write_json_atomic

logger = logging.getLogger(__name__)


class DocumentIngester:
    def __init__(self):
        self.processed_dir = settings.PROCESSED_DIR

    def compute_file_hash(self, file_path: Path) -> str:
        """Compute SHA-256 hash of a file."""
        hasher = hashlib.sha256()
        with open(file_path, "rb") as f:
            while chunk := f.read(8192):
                hasher.update(chunk)
        return hasher.hexdigest()

    def process_pdf(self, file_path: Path) -> dict:
        """Process a PDF, extracting text using PyMuPDF and Tesseract for images."""
        file_hash = self.compute_file_hash(file_path)
        cache_file = self.processed_dir / f"{file_hash}.json"

        if cache_file.exists():
            logger.info(f"Using cached extraction for {file_path.name}")
            with open(cache_file, encoding="utf-8") as f:
                return json.load(f)

        logger.info(f"Processing {file_path.name}")

        pages_data = []
        full_text = []
        ocr_page_count = 0

        with fitz.open(file_path) as doc:
            headings_by_page: dict[int, list[dict[str, object]]] = {}
            for lvl, title, pnum in doc.get_toc():
                headings_by_page.setdefault(pnum, []).append(
                    {"level": lvl, "title": title}
                )

            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                text = page.get_text("text").strip()
                used_ocr = False

                # If text is too short or doesn't exist, try OCR
                if len(text) < 50:
                    logger.debug(f"Page {page_num + 1} has little text, attempting OCR.")
                    try:
                        pix = page.get_pixmap()
                        with Image.open(io.BytesIO(pix.tobytes("png"))) as img:
                            ocr_text = pytesseract.image_to_string(img).strip()
                        if ocr_text:
                            text = ocr_text
                            used_ocr = True
                            ocr_page_count += 1
                    except Exception as e:
                        logger.warning(
                            f"OCR failed on page {page_num + 1} of {file_path.name}: {e}"
                        )

                pages_data.append(
                    {
                        "page_num": page_num + 1,
                        "text": text,
                        "used_ocr": used_ocr,
                        "headings": headings_by_page.get(page_num + 1, []),
                    }
                )
                full_text.append(text)

            pdf_meta = doc.metadata or {}
            total_pages = len(doc)

        extraction_quality = (
            round(1.0 - (ocr_page_count / total_pages), 2) if total_pages > 0 else 1.0
        )
        result = {
            "file_hash": file_hash,
            "filename": file_path.name,
            "total_pages": total_pages,
            "ocr_pages": ocr_page_count,
            "extraction_quality": extraction_quality,  # 1.0 = all native text, lower = more OCR
            "pdf_title": pdf_meta.get("title", ""),
            "pdf_author": pdf_meta.get("author", ""),
            "pages": pages_data,
            "full_text": "\n\n".join(full_text),
        }

        # Cache the result atomically so an interrupted run never leaves corrupt JSON.
        write_json_atomic(cache_file, result)

        return result
