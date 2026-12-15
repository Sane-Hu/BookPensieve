from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # App Settings
    APP_NAME: str = "BookPensieve"
    APP_VERSION: str = "0.1.0"

    # Paths
    BASE_DIR: Path = Path(__file__).parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    UPLOAD_DIR: Path = DATA_DIR / "uploads"
    PROCESSED_DIR: Path = DATA_DIR / "processed"
    CHROMA_DIR: Path = DATA_DIR / "chroma"
    CACHE_DIR: Path = DATA_DIR / "cache"
    LOG_DIR: Path = BASE_DIR / "logs"
    TEMPLATES_DIR: Path = BASE_DIR / "templates"

    # Models
    LLM_BASE_URL: str = "http://127.0.0.1:1234/v1"  # LM Studio; Ollama is http://localhost:11434/v1
    LLM_API_KEY: str = "local"
    EMBEDDING_MODEL: str = "text-embedding-nomic-embed-text-v1.5"
    GENERATION_MODEL: str = "google/gemma-4-e2b"

    # Chunking
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200

    # Feature Flags
    EXTERNAL_CONTEXT_ENABLED: bool = False  # Default OFF — book-grounded answers only

    # Streaming
    STREAM_TIMEOUT: int = 120  # seconds


settings = Settings()

# Ensure directories exist
for directory in [
    settings.UPLOAD_DIR,
    settings.PROCESSED_DIR,
    settings.CHROMA_DIR,
    settings.CACHE_DIR,
    settings.LOG_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)
