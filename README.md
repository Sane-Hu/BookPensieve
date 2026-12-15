# BookPensieve

BookPensieve is a local-first AI reading room for PDF books. Upload a book, let the app extract and index its pages, then chat with it through a grounded RAG pipeline that cites the source text instead of drifting into unsupported answers.

It is built for students, researchers, academics, and serious readers who want a private way to explore textbooks, papers, novels, and scanned documents using local or OpenAI-compatible model servers such as LM Studio and Ollama.

![BookPensieve library screenshot](docs/screenshots/Library.png)
_Library view with uploaded books._

![BookPensieve chat screenshot](docs/screenshots/chat.png)
_Streaming chat with book-grounded citations._

## Features

- **Local-first PDF processing** with files, extracted text, metadata, ChromaDB vectors, and scratchpad memory stored under `data/`.
- **Text PDF and scanned PDF support** using PyMuPDF first, with Tesseract OCR fallback for low-text/image-only pages.
- **Book metadata extraction** for title, author, language, tags, summaries, page count, OCR count, and extraction quality.
- **Adaptive chunking** tuned by book type, such as tighter chunks for textbooks and broader chunks for narrative continuity.
- **Persistent vector search** with local ChromaDB and OpenAI-compatible embedding endpoints.
- **LangChain/LangGraph RAG orchestration** for route -> retrieve -> generate pipelines.
- **Token-by-token streaming chat** through FastAPI Server-Sent Events.
- **Intent-aware querying** for fact lookup, summaries, study mode, quote lookup, and general chat.
- **Book-grounded answers by default** with optional external context clearly labeled when enabled.
- **Re-indexing and recovery tools** when a book exists in the library but has missing or stale vector chunks.
- **Warm "reading room" UI** built with FastAPI, Jinja2, HTMX, and vanilla CSS.

## Architecture Overview

BookPensieve is a modular monolith. `app.py` owns HTTP routes, templates, background tasks, model settings, and in-memory chat sessions. The domain work lives in small modules under `src/`.

![BookPensieve Architecture](docs/screenshots/Architecture.png)
_High-level architecture of BookPensieve._

```mermaid
flowchart TD
    A[Upload PDF] --> B[DocumentIngester]
    B --> C[Extract text with PyMuPDF]
    C --> D{Low text page?}
    D -- yes --> E[Tesseract OCR fallback]
    D -- no --> F[Page text artifacts]
    E --> F
    F --> G[MetadataExtractor]
    G --> H[BookProfile JSON]
    H --> I[DocumentIndexer]
    I --> J[OpenAI-compatible embeddings]
    J --> K[(Local ChromaDB)]
    K --> L[DocumentRetriever]
    M[User chat message] --> N[QueryRouter]
    N --> L
    L --> O[RAGOrchestrator]
    O --> P[Streaming answer with citations]
```

### Main Components

| Layer | Files | Responsibility |
| --- | --- | --- |
| Web app | `app.py`, `templates/` | FastAPI routes, upload flow, processing pages, profile pages, chat UI, SSE streaming, model settings |
| Configuration | `src/config.py` | Data paths, model names, endpoint URLs, feature flags, stream timeout |
| Ingestion | `src/ingestion.py` | PDF hashing, text extraction, OCR fallback, extraction quality tracking |
| Metadata | `src/metadata.py` | Book profile creation, summaries, tags, language/type inference, fallback metadata |
| Indexing | `src/indexing.py` | Adaptive chunking, embedding calls, ChromaDB persistence, re-index helpers |
| Query routing | `src/querying.py` | Intent classification and normalized retrieval query planning |
| Retrieval | `src/retrieval.py` | Semantic search, context validation, citation packaging, no-result handling |
| Generation | `src/generation.py` | LangGraph orchestration and LCEL streaming answer synthesis |
| Memory | `src/memory.py` | Per-book chat history and reusable scratchpad memory |
| Evaluation | `tests/` | Offline unit tests for app routes, ingestion, metadata, querying, retrieval, memory, and generation helpers |

### Data Layout

```text
data/
  uploads/      # Original uploaded PDFs
  processed/    # Extracted page JSON and *_meta.json book profiles
  chroma/       # Persistent ChromaDB vector store
  cache/        # Book scratchpads and reusable generated artifacts
logs/           # Runtime logs
```

## How It Works

1. **Upload** a PDF from the web UI.
2. **Extract** text using PyMuPDF. Pages without enough text are sent through Tesseract OCR.
3. **Profile** the book with metadata, tags, summary, language, type, extraction quality, and OCR stats.
4. **Chunk and index** page text into local ChromaDB using the configured embedding model.
5. **Chat** with the book. Queries are routed by intent, relevant chunks are retrieved, and the answer streams back with page citations.
6. **Recover or re-index** from the book profile page if the vector index is missing or stale.

## Requirements

- Python **3.12+**
- [`uv`](https://docs.astral.sh/uv/) for Python dependency management
- Tesseract OCR for scanned PDFs
- A local or remote OpenAI-compatible model endpoint

Recommended local model servers:

- **LM Studio** at `http://127.0.0.1:1234/v1`
- **Ollama** at `http://localhost:11434/v1`

Default model settings in `src/config.py`:

```text
LLM_BASE_URL=http://127.0.0.1:1234/v1
GENERATION_MODEL=google/gemma-4-e2b
EMBEDDING_MODEL=text-embedding-nomic-embed-text-v1.5
LLM_API_KEY=local
```

You can override these with a `.env` file or change them from the app header at runtime.

## Installation

Clone the repository and install dependencies:

```bash
git clone <your-repo-url>
cd BookPensieve
uv sync
```

Install Tesseract OCR.

On Debian/Ubuntu:

```bash
sudo apt-get update
sudo apt-get install -y tesseract-ocr
```

Or use the helper script:

```bash
chmod +x setup.sh
./setup.sh
```

The helper script checks for Tesseract and can optionally install Ollama plus default local models.

## Model Setup

### Option 1: LM Studio

1. Start LM Studio.
2. Load a chat model and an embedding model.
3. Enable the local OpenAI-compatible server.
4. Confirm the server URL is `http://127.0.0.1:1234/v1`.
5. Set the matching generation and embedding model IDs in `.env`, `src/config.py`, or the app header.

Example `.env`:

```bash
LLM_BASE_URL=http://127.0.0.1:1234/v1
LLM_API_KEY=local
GENERATION_MODEL=google/gemma-4-e2b
EMBEDDING_MODEL=text-embedding-nomic-embed-text-v1.5
EXTERNAL_CONTEXT_ENABLED=false
```

### Option 2: Ollama

Start Ollama and pull models:

```bash
ollama serve
ollama pull nomic-embed-text
ollama pull gemma4:e2b
```

Then configure:

```bash
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
GENERATION_MODEL=gemma4:e2b
EMBEDDING_MODEL=nomic-embed-text
```

## Running the App

Start the FastAPI server:

```bash
uv run app.py
```

Or run Uvicorn directly:

```bash
uv run uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

Open:

```text
http://localhost:8000
```

## Running with Docker

Build and run with Docker Compose:

```bash
cp .env.example .env
# Then set LLM_BASE_URL in .env to reach your host LLM server:
#   LM Studio: http://host.docker.internal:1234/v1
#   Ollama:    http://host.docker.internal:11434/v1
docker compose up --build
```

The app is available at `http://localhost:8000` and exposes a health check at `/health`. Uploads, extracted text, ChromaDB data, and logs persist in the named Docker volumes `bookpensieve_data` and `bookpensieve_logs`. Note that `docker compose down -v` deletes those volumes and their data.

Or build and run with Docker directly:

```bash
docker build -t bookpensieve .
docker run --rm -p 8000:8000 \
  -e LLM_BASE_URL=http://host.docker.internal:1234/v1 \
  -v bookpensieve_data:/app/data -v bookpensieve_logs:/app/logs \
  --add-host host.docker.internal:host-gateway \
  bookpensieve
```

## Usage

1. Visit the **Library** at `/`.
2. Click **Upload** and add a PDF.
3. Wait for extraction, metadata generation, and indexing.
4. Open the book profile to review metadata, extraction quality, OCR usage, and index status.
5. Click **Chat** and ask questions such as:
   - "Summarize the main argument of this book."
   - "What are the fundamental theorems covered here?"
   - "Explain this chapter in study mode."
   - "Find the exact quote about attention."
6. Use **Re-index Book** from the profile page if the index status shows zero chunks.
7. Use **Delete Book** to remove the uploaded PDF, processed JSON, Chroma chunks, and memory state.

![BookPensieve upload screenshot](docs/screenshots/upload.png)
_PDF upload flow._

![BookPensieve profile screenshot](docs/screenshots/profile.png)
_Book profile with extraction and indexing status._

## Routes

| Route | Purpose |
| --- | --- |
| `GET /` | Library view |
| `GET /upload` | Upload form |
| `POST /upload` | Upload and process a PDF |
| `GET /processing/{file_hash}` | Processing status page |
| `GET /book/{file_hash}` | Book profile |
| `GET /book/{file_hash}/index-status` | HTMX index status fragment |
| `POST /book/{file_hash}/reindex` | Force re-index for a processed book |
| `POST /book/{file_hash}/delete` | Delete book files, vectors, and memory |
| `GET /chat/{file_hash}` | Chat interface |
| `GET /chat/{file_hash}/stream` | SSE token stream endpoint |
| `POST /chat/{file_hash}/clear` | Clear chat history for a book |
| `POST /settings/model` | Update model endpoint/settings from the UI |

## Configuration

BookPensieve uses `pydantic-settings`, so values can be set in `.env`:

```bash
APP_NAME=BookPensieve
LLM_BASE_URL=http://127.0.0.1:1234/v1
LLM_API_KEY=local
GENERATION_MODEL=google/gemma-4-e2b
EMBEDDING_MODEL=text-embedding-nomic-embed-text-v1.5
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
EXTERNAL_CONTEXT_ENABLED=false
STREAM_TIMEOUT=120
```

External context is off by default. When enabled, generated answers must explicitly label any non-book facts as `[External Knowledge]`.

## Testing

Run the test suite:

```bash
uv run pytest
```

Run the linter:

```bash
uv run ruff check .
```

Useful checks while developing:

```bash
uv run python test_stream.py
uv run pytest tests/test_querying.py
```

## CI

The GitHub Actions workflow in `.github/workflows/ci.yml` runs on pull requests and manual dispatches. It installs dependencies with `uv`, runs `uv run ruff check .`, runs the offline `pytest` suite, and verifies that the Docker image builds (without pushing it).

## Troubleshooting

### The app says it cannot connect to the LLM server

Make sure LM Studio or Ollama is running and that `LLM_BASE_URL` matches the server:

```text
LM Studio: http://127.0.0.1:1234/v1
Ollama:    http://localhost:11434/v1
```

### The model is not found

The generation or embedding model ID in BookPensieve must match the exact model name exposed by your server. Update it in `.env` or the app header.

### A book appears in the library but chat has no citations

Open the book profile and check the index status. If it has zero chunks, click **Re-index Book**. The app also checks for missing indexes on startup and attempts to repair them in the background.

### OCR does not work for scanned PDFs

Confirm Tesseract is installed:

```bash
tesseract --version
```

### Processing fails but the app keeps running

BookPensieve follows a "fail loudly" approach: connection refusals, indexing errors, and missing model errors are surfaced in the UI so you can fix the underlying issue without digging through hidden console state.

## Development Notes

- The frontend is server-rendered with Jinja2 and HTMX rather than a heavy SPA.
- Chat streaming uses Server-Sent Events.
- ChromaDB is persisted locally in `data/chroma`.
- Uploaded PDFs and processed artifacts are local files. Be careful before committing anything under `data/`.
- The app maintains chat sessions in process memory, with reusable book scratchpads cached under `data/cache`.

## Project Status

The current implementation supports the full local upload -> extract/OCR -> metadata -> index -> chat workflow. The updated plan also tracks ongoing hardening around LangChain-native streaming, indexing recovery, and fail-loud UX for local model server issues.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
