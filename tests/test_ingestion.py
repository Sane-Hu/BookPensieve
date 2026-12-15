import fitz

from src.ingestion import DocumentIngester


def _make_pdf(path, text: str = ""):
    doc = fitz.open()
    page = doc.new_page()
    if text:
        page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()


def test_process_pdf_extracts_native_text_and_caches(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    _make_pdf(
        pdf_path,
        "BookPensieve extracts native text from a PDF page when enough text is present.",
    )
    ingester = DocumentIngester()
    ingester.processed_dir = tmp_path / "processed"
    ingester.processed_dir.mkdir()

    result = ingester.process_pdf(pdf_path)

    assert len(result["file_hash"]) == 64
    assert result["filename"] == "sample.pdf"
    assert result["total_pages"] == 1
    assert result["ocr_pages"] == 0
    assert result["extraction_quality"] == 1.0
    assert "BookPensieve extracts native text" in result["pages"][0]["text"]

    cache_file = ingester.processed_dir / f"{result['file_hash']}.json"
    assert cache_file.exists()
    assert ingester.process_pdf(pdf_path) == result


def test_process_pdf_uses_ocr_fallback(tmp_path, monkeypatch):
    pdf_path = tmp_path / "scan.pdf"
    _make_pdf(pdf_path)
    ingester = DocumentIngester()
    ingester.processed_dir = tmp_path / "processed"
    ingester.processed_dir.mkdir()

    monkeypatch.setattr(
        "src.ingestion.pytesseract.image_to_string",
        lambda image: "Recovered OCR text",
    )

    result = ingester.process_pdf(pdf_path)

    assert result["ocr_pages"] == 1
    assert result["extraction_quality"] == 0.0
    assert result["pages"][0]["used_ocr"] is True
    assert result["pages"][0]["text"] == "Recovered OCR text"
