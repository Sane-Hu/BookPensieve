import asyncio
import hashlib

import httpx
import pytest

import app as bookpensieve_app
from src.storage import write_json_atomic


async def _request(method: str, url: str, **kwargs) -> httpx.Response:
    transport = httpx.ASGITransport(app=bookpensieve_app.app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://testserver",
        follow_redirects=False,
    ) as client:
        return await client.request(method, url, **kwargs)


def test_health_endpoint():
    response = asyncio.run(_request("GET", "/health"))

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "app": "BookPensieve",
        "version": "0.1.0",
    }


@pytest.mark.parametrize("path", ["/", "/upload"])
def test_pages_render(path):
    response = asyncio.run(_request("GET", path))

    assert response.status_code == 200
    assert "BookPensieve" in response.text


@pytest.mark.parametrize("path", ["/book/missing", "/chat/missing"])
def test_missing_book_pages_return_404(path):
    response = asyncio.run(_request("GET", path))

    assert response.status_code == 404


def test_upload_rejects_non_pdf():
    response = asyncio.run(
        _request(
            "POST",
            "/upload",
            files={"file": ("notes.txt", b"not a pdf", "text/plain")},
        )
    )

    assert response.status_code == 400
    assert "Only PDF files are supported" in response.text


def test_upload_sanitizes_filename_and_schedules_processing(
    tmp_path, monkeypatch
):
    upload_dir = tmp_path / "uploads"
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir()
    monkeypatch.setattr(bookpensieve_app.settings, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(bookpensieve_app.settings, "PROCESSED_DIR", processed_dir)

    recorded = []

    async def fake_process(file_hash, file_path):
        recorded.append((file_hash, file_path))

    monkeypatch.setattr(bookpensieve_app, "background_process_book", fake_process)

    content = b"%PDF-1.4 fake pdf body"
    expected_hash = hashlib.sha256(content).hexdigest()
    response = asyncio.run(
        _request(
            "POST",
            "/upload",
            files={"file": ("../../evil.pdf", content, "application/pdf")},
        )
    )

    assert response.status_code == 303
    assert response.headers["location"] == f"/processing/{expected_hash}"
    saved_path = upload_dir / "evil.pdf"
    assert saved_path.read_bytes() == content
    assert recorded == [(expected_hash, saved_path)]


def test_set_model_parses_checkbox_values(tmp_path, monkeypatch):
    monkeypatch.setattr(bookpensieve_app.settings, "GENERATION_MODEL", "old")
    monkeypatch.setattr(bookpensieve_app.settings, "LLM_BASE_URL", "http://old")
    monkeypatch.setattr(
        bookpensieve_app.settings, "EXTERNAL_CONTEXT_ENABLED", False
    )
    monkeypatch.setattr(
        bookpensieve_app, "orchestrator", bookpensieve_app.orchestrator
    )
    monkeypatch.setattr(bookpensieve_app, "indexer", bookpensieve_app.indexer)
    monkeypatch.setattr(
        bookpensieve_app, "metadata_extractor", bookpensieve_app.metadata_extractor
    )
    monkeypatch.setattr(bookpensieve_app, "RAGOrchestrator", lambda: "orchestrator")
    monkeypatch.setattr(bookpensieve_app, "DocumentIndexer", lambda: "indexer")
    monkeypatch.setattr(
        bookpensieve_app, "MetadataExtractor", lambda: "metadata_extractor"
    )

    response = asyncio.run(
        _request(
            "POST",
            "/settings/model",
            data={
                "model": "new-model",
                "base_url": "http://localhost:11434/v1/",
                "external_context": "false",
            },
            headers={"referer": "http://testserver/upload"},
        )
    )

    assert response.status_code == 303
    assert response.headers["location"] == "http://testserver/upload"
    assert bookpensieve_app.settings.GENERATION_MODEL == "new-model"
    assert bookpensieve_app.settings.LLM_BASE_URL == "http://localhost:11434/v1"
    assert bookpensieve_app.settings.EXTERNAL_CONTEXT_ENABLED is False

    asyncio.run(
        _request(
            "POST",
            "/settings/model",
            data={
                "model": "new-model",
                "base_url": "http://localhost:11434/v1",
                "external_context": "on",
            },
        )
    )
    assert bookpensieve_app.settings.EXTERNAL_CONTEXT_ENABLED is True


def test_background_process_book_marks_done_and_writes_metadata(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(bookpensieve_app.settings, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(
        bookpensieve_app,
        "process_book",
        lambda path, file_hash: {
            "extraction": {"file_hash": file_hash},
            "metadata": {"file_hash": file_hash, "title": "Test Book"},
        },
    )
    monkeypatch.setattr(
        bookpensieve_app,
        "index_book",
        lambda profile: {"chunks_indexed": 3},
    )
    monkeypatch.setattr(bookpensieve_app, "processing_status", {})
    monkeypatch.setattr(bookpensieve_app, "chat_memories", {})

    asyncio.run(
        bookpensieve_app.background_process_book(
            "testhash", tmp_path / "book.pdf"
        )
    )

    assert bookpensieve_app.processing_status["testhash"]["status"] == "done"
    meta_path = tmp_path / "testhash_meta.json"
    assert meta_path.exists()
    assert '"title": "Test Book"' in meta_path.read_text(encoding="utf-8")


def test_processing_page_redirects_when_completed(monkeypatch):
    monkeypatch.setitem(
        bookpensieve_app.processing_status,
        "completedhash",
        {"status": "completed"},
    )

    response = asyncio.run(_request("GET", "/processing/completedhash"))
    assert response.status_code == 303
    assert response.headers["location"] == "/book/completedhash"

    htmx_response = asyncio.run(
        _request(
            "GET",
            "/processing/completedhash",
            headers={"hx-request": "true"},
        )
    )
    assert htmx_response.status_code == 200
    assert htmx_response.headers["HX-Redirect"] == "/book/completedhash"


def test_atomic_json_writer_creates_valid_file(tmp_path):
    target = tmp_path / "nested" / "data.json"
    write_json_atomic(target, {"ok": True})

    assert target.exists()
    assert '"ok": true' in target.read_text(encoding="utf-8")
    assert list(target.parent.glob("*.tmp")) == []
