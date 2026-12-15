import json
import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import BackgroundTasks, FastAPI, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
from fastapi.templating import Jinja2Templates

from src.config import settings
from src.generation import RAGOrchestrator
from src.indexing import DocumentIndexer
from src.ingestion import DocumentIngester
from src.memory import MemoryManager
from src.metadata import MetadataExtractor
from src.storage import write_json_atomic

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers shared between startup and request handlers
# ---------------------------------------------------------------------------

def _parse_bool(value: str | None) -> bool:
    """Parse common HTML form boolean values."""
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def _load_all_books() -> list:
    """Return all books from the processed directory."""
    books = []
    if settings.PROCESSED_DIR.exists():
        for meta_file in settings.PROCESSED_DIR.glob("*_meta.json"):
            try:
                with open(meta_file, encoding="utf-8") as f:
                    books.append(json.load(f))
            except (OSError, json.JSONDecodeError) as e:
                logger.error(f"Error reading {meta_file}: {e}")
    return books


def _load_extraction(file_hash: str) -> dict | None:
    """Load the extraction cache for a book; return None if missing or invalid."""
    cache = settings.PROCESSED_DIR / f"{file_hash}.json"
    if not cache.exists():
        return None
    try:
        with open(cache, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        logger.error(f"Error reading extraction cache {cache}: {e}")
        return None
    return data if isinstance(data, dict) else None


def _load_metadata(file_hash: str) -> dict | None:
    meta = settings.PROCESSED_DIR / f"{file_hash}_meta.json"
    if not meta.exists():
        return None
    try:
        with open(meta, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        logger.error(f"Error reading metadata {meta}: {e}")
        return None
    return data if isinstance(data, dict) else None


# ---------------------------------------------------------------------------
# Lifespan — startup auto-index
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── LLM server health check ──────────────────────────────────────────
    logger.info(f"Checking LLM Server at {settings.LLM_BASE_URL}...")
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.get(f"{settings.LLM_BASE_URL}/models", timeout=3.0)
            if resp.status_code == 200:
                logger.info("LLM Server is reachable!")
            else:
                logger.warning(f"LLM Server returned {resp.status_code}")
    except Exception:
        logger.warning(
            f"Could not reach LLM Server at {settings.LLM_BASE_URL}. "
            "Is Ollama / LM Studio running?"
        )

    # ── Auto-index any books that are in the Library but not in ChromaDB ──
    books = _load_all_books()
    missing = []
    for book in books:
        fh = book.get("file_hash", "")
        if fh and indexer.get_chunk_count(fh) == 0:
            extraction = _load_extraction(fh)
            if extraction:
                missing.append((fh, extraction, book))

    if missing:
        logger.info(
            f"Auto-indexing {len(missing)} book(s) that have 0 chunks in ChromaDB…"
        )
        for fh, _extraction, _meta in missing:
            processing_status[f"{fh}_reindex"] = {"status": "processing"}

        def _auto_index():
            for fh, extraction, meta in missing:
                try:
                    count = indexer.index_document(extraction, meta, force=True)
                    processing_status[f"{fh}_reindex"] = {
                        "status": "done",
                        "chunks": count,
                    }
                    logger.info(f"Auto-indexed {fh[:12]}… → {count} chunks")
                except Exception as e:
                    logger.error(f"Auto-index failed for {fh[:12]}…: {e}")
                    processing_status[f"{fh}_reindex"] = {
                        "status": "error",
                        "message": str(e),
                    }

        threading.Thread(target=_auto_index, daemon=True).start()
    else:
        logger.info("All Library books already indexed. Nothing to do.")

    yield


# ---------------------------------------------------------------------------
# App + module instances
# ---------------------------------------------------------------------------

app = FastAPI(lifespan=lifespan)
templates = Jinja2Templates(directory=str(settings.TEMPLATES_DIR))

ingester = DocumentIngester()
metadata_extractor = MetadataExtractor()
indexer = DocumentIndexer()
orchestrator = RAGOrchestrator()

# In-memory state
processing_status: dict[str, dict[str, Any]] = {}
chat_memories: dict[str, MemoryManager] = {}


def get_memory(file_hash: str) -> MemoryManager:
    if file_hash not in chat_memories:
        chat_memories[file_hash] = MemoryManager()
    return chat_memories[file_hash]


# ---------------------------------------------------------------------------
# Background processing helpers
# ---------------------------------------------------------------------------

def _fallback_metadata(file_hash: str, filename: str, extraction: dict, error: str) -> dict:
    title = filename.rsplit(".", 1)[0].replace("_", " ").replace("-", " ").title()
    return {
        "file_hash": file_hash,
        "filename": filename,
        "title": title,
        "author": "Unknown",
        "language": "unknown",
        "total_pages": extraction.get("total_pages", 0),
        "ocr_pages": extraction.get("ocr_pages", 0),
        "extraction_quality": extraction.get("extraction_quality", 1.0),
        "summary": (
            "⚠️ Automatic metadata extraction failed (LLM may be unavailable). "
            "The book text was still indexed — you can chat with it normally."
        ),
        "tags": [],
        "book_type": "Unknown",
        "metadata_warning": error,
    }

# ---------------------------------------------------------------------------
# Core Pipeline Interfaces
# ---------------------------------------------------------------------------

def process_book(file_path: Path, file_hash: str) -> dict:
    """Stage 1 & 2: Extract text and metadata, returning the BookProfile."""
    extraction = ingester.process_pdf(file_path)
    metadata = metadata_extractor.process_metadata(extraction)
    return {
        "extraction": extraction,
        "metadata": metadata
    }

def index_book(book_profile: dict, force: bool = False) -> dict:
    """Stage 3: Index the book profile into ChromaDB, returning IndexResult."""
    chunks_indexed = indexer.index_document(book_profile["extraction"], book_profile["metadata"], force=force)
    return {"chunks_indexed": chunks_indexed}

# ---------------------------------------------------------------------------
# Background Tasks
# ---------------------------------------------------------------------------

async def background_process_book(file_hash: str, file_path: Path):
    """
    Orchestrates the asynchronous ingestion pipeline.
    Errors are captured in processing_status to fail loudly in the UI.
    """
    logger.info(f"Starting background job for {file_hash}")
    processing_status[file_hash] = {"status": "processing", "step": "extraction"}

    # Stage 1 & 2: Process Book (Extraction + Metadata)
    try:
        book_profile = process_book(file_path, file_hash)

        # Save metadata to disk
        meta_file = settings.PROCESSED_DIR / f"{file_hash}_meta.json"
        write_json_atomic(meta_file, book_profile["metadata"])

    except Exception as e:
        logger.error(f"Process Book FAILED: {e}")
        processing_status[file_hash] = {"status": "error", "message": f"Book processing failed: {e}"}
        return

    # Stage 3: Index Book
    processing_status[file_hash] = {"status": "processing", "step": "indexing"}
    try:
        index_result = index_book(book_profile)
        logger.info(f"Indexing completed. Chunks: {index_result['chunks_indexed']}")
    except Exception as e:
        logger.error(f"Index Book FAILED: {e}")
        processing_status[file_hash] = {"status": "error", "message": f"Vector indexing failed: {e}"}
        return

    # Cleanup and finalize
    processing_status[file_hash] = {"status": "done", "metadata": book_profile["metadata"]}
    logger.info(f"Job complete for {file_hash}")


def background_reindex(file_hash: str, extraction: dict, metadata: dict):
    """Re-index an already-processed book (force=True clears existing chunks first)."""
    # Fake a book_profile so we can reuse indexer
    book_profile = {"extraction": extraction, "metadata": metadata}

    # Actually index it (force=True deletes old chunks first).
    try:
        logger.info(f"Re-indexing {file_hash[:12]}…")
        index_result = index_book(book_profile, force=True)
        processing_status[f"{file_hash}_reindex"] = {"status": "done", "chunks": index_result['chunks_indexed']}
        logger.info(f"Re-indexed {file_hash[:12]}… → {index_result['chunks_indexed']} chunks")
    except Exception as e:
        logger.error(f"Re-index failed for {file_hash[:12]}…: {e}")
        processing_status[f"{file_hash}_reindex"] = {
            "status": "error",
            "message": str(e),
        }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
    }


@app.get("/", response_class=HTMLResponse)
async def library_page(request: Request):
    books = _load_all_books()
    return templates.TemplateResponse(
        request=request,
        name="library.html",
        context={
            "books": books,
            "current_model": settings.GENERATION_MODEL,
            "current_base_url": settings.LLM_BASE_URL,
            "external_context_enabled": settings.EXTERNAL_CONTEXT_ENABLED,
        },
    )


@app.post("/settings/model")
async def set_model(
    request: Request,
    model: str = Form(...),
    base_url: str = Form(...),
    external_context: str | None = Form(None),
):
    if model.strip():
        settings.GENERATION_MODEL = model.strip()
    if base_url.strip():
        settings.LLM_BASE_URL = base_url.strip().rstrip("/")
    settings.EXTERNAL_CONTEXT_ENABLED = _parse_bool(external_context)
    global orchestrator, indexer, metadata_extractor
    orchestrator = RAGOrchestrator()
    indexer = DocumentIndexer()
    metadata_extractor = MetadataExtractor()
    referer = request.headers.get("referer", "/")
    return RedirectResponse(url=referer, status_code=303)


@app.get("/upload", response_class=HTMLResponse)
async def upload_page(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="upload.html",
        context={
            "current_model": settings.GENERATION_MODEL,
            "current_base_url": settings.LLM_BASE_URL,
            "external_context_enabled": settings.EXTERNAL_CONTEXT_ENABLED,
        },
    )


@app.post("/upload")
async def handle_upload(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    filename = Path((file.filename or "").replace("\\", "/")).name
    if not filename or not filename.lower().endswith(".pdf"):
        return HTMLResponse("<p>Only PDF files are supported.</p>", status_code=400)

    settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    file_path = settings.UPLOAD_DIR / filename
    with open(file_path, "wb") as f:
        while chunk := await file.read(1024 * 1024):
            f.write(chunk)
    await file.close()

    file_hash = ingester.compute_file_hash(file_path)

    # If meta exists AND the book is already indexed → go straight to profile
    meta_file = settings.PROCESSED_DIR / f"{file_hash}_meta.json"
    if meta_file.exists() and indexer.is_indexed(file_hash):
        return RedirectResponse(url=f"/book/{file_hash}", status_code=303)

    # If meta exists but NOT indexed → trigger re-index only
    if meta_file.exists() and not indexer.is_indexed(file_hash):
        extraction = _load_extraction(file_hash)
        metadata = _load_metadata(file_hash)
        if extraction and metadata:
            processing_status[f"{file_hash}_reindex"] = {"status": "processing"}
            background_tasks.add_task(background_reindex, file_hash, extraction, metadata)
        return RedirectResponse(url=f"/book/{file_hash}", status_code=303)

    # Brand new book — full pipeline
    processing_status[file_hash] = {"status": "processing"}
    background_tasks.add_task(background_process_book, file_hash, file_path)
    return RedirectResponse(url=f"/processing/{file_hash}", status_code=303)


@app.get("/processing/{file_hash}", response_class=HTMLResponse)
async def processing_page(request: Request, file_hash: str):
    status_info = processing_status.get(file_hash, {"status": "unknown"})

    if status_info["status"] in ("done", "completed"):
        if "hx-request" in request.headers:
            response = HTMLResponse("")
            response.headers["HX-Redirect"] = f"/book/{file_hash}"
            return response
        return RedirectResponse(url=f"/book/{file_hash}", status_code=303)
    if status_info["status"] == "error":
        return templates.TemplateResponse(
            request=request,
            name="error.html",
            context={
                "message": status_info.get("message", "Unknown error."),
                "current_model": settings.GENERATION_MODEL,
                "current_base_url": settings.LLM_BASE_URL,
                "external_context_enabled": settings.EXTERNAL_CONTEXT_ENABLED,
            },
            status_code=500,
        )

    return templates.TemplateResponse(
        request=request,
        name="processing.html",
        context={
            "file_hash": file_hash,
            "current_model": settings.GENERATION_MODEL,
            "current_base_url": settings.LLM_BASE_URL,
            "external_context_enabled": settings.EXTERNAL_CONTEXT_ENABLED,
        },
    )


@app.get("/book/{file_hash}", response_class=HTMLResponse)
async def book_profile(request: Request, file_hash: str):
    metadata = _load_metadata(file_hash)
    if metadata is None:
        return HTMLResponse("<h1>Book not found</h1><a href='/'>Go to Library</a>", status_code=404)

    extraction = {}
    full = _load_extraction(file_hash)
    if full is not None:
        extraction = {
            "total_pages": full.get("total_pages", "?"),
            "extraction_quality": full.get("extraction_quality", 1.0),
            "ocr_pages": full.get("ocr_pages", 0),
        }

    chunk_count = indexer.get_chunk_count(file_hash)
    reindex_info = processing_status.get(f"{file_hash}_reindex", {})
    processing_warning = processing_status.get(file_hash, {}).get("warning", "")

    return templates.TemplateResponse(
        request=request,
        name="profile.html",
        context={
            "file_hash": file_hash,
            "metadata": metadata,
            "extraction": extraction,
            "chunk_count": chunk_count,
            "reindex_info": reindex_info,
            "processing_warning": processing_warning,
            "current_model": settings.GENERATION_MODEL,
            "current_base_url": settings.LLM_BASE_URL,
            "external_context_enabled": settings.EXTERNAL_CONTEXT_ENABLED,
        },
    )


@app.get("/book/{file_hash}/index-status", response_class=HTMLResponse)
async def book_index_status(request: Request, file_hash: str):
    """
    HTMX fragment — returns the indexing status card content.
    Polled every 3 s by the profile page while re-indexing is in progress.
    """
    chunk_count = indexer.get_chunk_count(file_hash)
    reindex_info = processing_status.get(f"{file_hash}_reindex", {})
    return templates.TemplateResponse(
        request=request,
        name="_index_status_fragment.html",
        context={
            "file_hash": file_hash,
            "chunk_count": chunk_count,
            "reindex_info": reindex_info,
        },
    )


@app.post("/book/{file_hash}/reindex")
async def reindex_book(file_hash: str, background_tasks: BackgroundTasks):
    """
    Trigger a force re-index for an already-processed book.
    Loads extraction from cache and metadata from _meta.json, then runs
    background_reindex (delete existing chunks → re-embed → persist).
    """
    extraction = _load_extraction(file_hash)
    metadata = _load_metadata(file_hash)

    if extraction is None:
        return HTMLResponse(
            "<p>Extraction cache missing. Please re-upload the PDF.</p>",
            status_code=400,
        )
    if metadata is None:
        return HTMLResponse(
            "<p>Metadata file missing. Please re-upload the PDF.</p>",
            status_code=400,
        )

    processing_status[f"{file_hash}_reindex"] = {"status": "processing"}
    background_tasks.add_task(background_reindex, file_hash, extraction, metadata)
    return RedirectResponse(url=f"/book/{file_hash}", status_code=303)


@app.post("/book/{file_hash}/delete")
async def delete_book(file_hash: str):
    """
    Delete a book and all associated files/state.
    """
    logger.info(f"Deleting book with hash {file_hash}...")

    # 1. Retrieve metadata to find filename
    metadata = _load_metadata(file_hash)

    # 2. Delete document chunks from index
    indexer.delete_document(file_hash)

    # 3. Remove metadata and extraction files
    meta_file = settings.PROCESSED_DIR / f"{file_hash}_meta.json"
    if meta_file.exists():
        try:
            meta_file.unlink()
        except Exception as e:
            logger.error(f"Error deleting meta file {meta_file}: {e}")

    extraction_cache = settings.PROCESSED_DIR / f"{file_hash}.json"
    if extraction_cache.exists():
        try:
            extraction_cache.unlink()
        except Exception as e:
            logger.error(f"Error deleting extraction cache {extraction_cache}: {e}")

    # 4. Remove uploaded PDF
    if metadata and metadata.get("filename"):
        upload_path = settings.UPLOAD_DIR / Path(metadata["filename"]).name
        if upload_path.exists():
            try:
                upload_path.unlink()
            except Exception as e:
                logger.error(f"Error deleting uploaded file {upload_path}: {e}")

    # 5. Remove persistent scratchpad memory
    try:
        mem = get_memory(file_hash)
        mem.delete_book_memory(file_hash)
    except Exception as e:
        logger.error(f"Error deleting memory for {file_hash}: {e}")

    # 6. Clear in-memory state
    chat_memories.pop(file_hash, None)
    processing_status.pop(file_hash, None)
    processing_status.pop(f"{file_hash}_reindex", None)

    logger.info(f"Successfully deleted book with hash {file_hash}")
    return RedirectResponse(url="/", status_code=303)


@app.get("/chat/{file_hash}", response_class=HTMLResponse)
async def chat_page(request: Request, file_hash: str):
    metadata = _load_metadata(file_hash)
    if metadata is None:
        return HTMLResponse("<h1>Book not found</h1><a href='/'>Go to Library</a>", status_code=404)

    mem = get_memory(file_hash)
    messages = mem.get_session_history()
    chunk_count = indexer.get_chunk_count(file_hash)

    return templates.TemplateResponse(
        request=request,
        name="chat.html",
        context={
            "file_hash": file_hash,
            "metadata": metadata,
            "messages": messages,
            "no_index_warning": chunk_count == 0,
            "current_model": settings.GENERATION_MODEL,
            "current_base_url": settings.LLM_BASE_URL,
            "external_context_enabled": settings.EXTERNAL_CONTEXT_ENABLED,
        },
    )


@app.get("/chat/{file_hash}/stream")
async def chat_stream(file_hash: str, query: str, request: Request):
    """
    SSE streaming endpoint.
    Saves user message (with dedup), streams response, saves assistant answer on [DONE].
    """
    mem = get_memory(file_hash)

    history = mem.get_session_history()
    last = history[-1] if history else None
    if not (last and last["role"] == "user" and last["content"] == query):
        mem.add_message("user", query)

    memory_state = list(mem.get_session_history())
    full_answer_parts: list[str] = []
    had_error = False

    async def event_generator():
        nonlocal had_error
        try:
            async for chunk in orchestrator.astream_answer(query, file_hash, memory_state):
                if chunk == "data: [DONE]\n\n":
                    full_answer = "".join(full_answer_parts).replace("\\n", "\n")
                    if full_answer.strip() and not had_error:
                        # Remove the pre-added user message so update_memory can add it cleanly if needed,
                        # or just call update_memory which we tweaked to handle both.
                        # Actually, our memory.py update_memory adds both. So we must pop the user message first.
                        if mem.session_memory and mem.session_memory[-1]["role"] == "user":
                            mem.session_memory.pop()
                        mem.update_memory(query, full_answer, {})
                    yield "data: [DONE]\n\n"
                    return
                token = chunk[6:].rstrip("\n")
                if token.startswith("⚠️"):
                    had_error = True
                elif token:
                    full_answer_parts.append(token)
                yield chunk
        except Exception as e:
            logger.error(f"SSE stream error: {e}")
            err = str(e)
            if "not_found_error" in err or "not found" in err:
                msg = f"⚠️ Model '{settings.GENERATION_MODEL}' not found. Update the model name in Settings."
            elif "Connection" in err or "ConnectError" in err:
                msg = f"⚠️ Cannot connect to {settings.LLM_BASE_URL}. Start your LLM server."
            else:
                msg = f"⚠️ Error: {err}"
            yield f"data: {msg.replace(chr(10), ' ')}\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@app.post("/chat/{file_hash}/clear")
async def clear_chat(file_hash: str):
    mem = get_memory(file_hash)
    mem.clear_session()
    return RedirectResponse(url=f"/chat/{file_hash}", status_code=303)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
