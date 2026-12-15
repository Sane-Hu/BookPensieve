from langchain_core.runnables import Runnable

from src.metadata import MetadataExtractor


class _FakeResponse:
    def __init__(self, content: str):
        self.content = content


class _FakeLLM(Runnable):
    def __init__(self, content: str):
        self.content = content

    def invoke(self, inputs, config=None, **kwargs):
        return _FakeResponse(self.content)


def test_extract_metadata_strips_thinking_and_parses_fenced_json():
    extractor = MetadataExtractor()
    extractor.llm = _FakeLLM(
        "<think>Reasoning about the book.</think>\n"
        "```json\n"
        '{"title": "Test Book", "author": "Test Author", '
        '"summary": "Summary", "tags": ["test"], '
        '"book_type": "novel", "language": "en"}\n'
        "```"
    )

    result = extractor.extract_metadata_via_llm("Dummy text")

    assert result["title"] == "Test Book"
    assert result["book_type"] == "novel"
    assert result["language"] == "en"


def test_extract_metadata_falls_back_on_invalid_response():
    extractor = MetadataExtractor()
    extractor.llm = _FakeLLM("this is not json")

    result = extractor.extract_metadata_via_llm("Dummy text")

    assert result["title"] == "Unknown"
    assert result["tags"] == []
    assert result["book_type"] == "Unknown"


def test_process_metadata_merges_and_deduplicates_tags(monkeypatch):
    extractor = MetadataExtractor()
    monkeypatch.setattr(
        extractor,
        "extract_metadata_via_llm",
        lambda text: {
            "title": "LLM Title",
            "author": "LLM Author",
            "summary": "LLM summary",
            "tags": ["Classic", "Sci-Fi"],
            "book_type": "novel",
            "language": "en",
        },
    )
    monkeypatch.setattr(
        extractor,
        "fetch_google_books_metadata",
        lambda title, author="": {
            "title": "Google Title",
            "authors": ["Google Author"],
            "description": "Google description",
            "categories": ["Fiction", "Classic"],
        },
    )
    extraction = {
        "file_hash": "abc",
        "filename": "book.pdf",
        "pdf_title": "",
        "pdf_author": "",
        "total_pages": 10,
        "ocr_pages": 1,
        "extraction_quality": 0.9,
        "pages": [{"text": "First page text"}],
    }

    metadata = extractor.process_metadata(extraction)

    assert metadata["title"] == "Google Title"
    assert metadata["author"] == "Google Author"
    assert metadata["summary"] == "Google description"
    assert metadata["tags"] == ["Fiction", "Classic", "Sci-Fi"]
    assert metadata["total_pages"] == 10
    assert metadata["file_hash"] == "abc"
