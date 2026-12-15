"""Application settings loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration; secrets are read from the environment, never source control."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "RAG-Compass Multimodal"
    app_env: str = "development"
    log_level: str = "INFO"
    data_dir: Path = Path("data")
    database_path: Path = Path("data/rag_compass.sqlite3")

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dimension: int = 384
    embedding_provider: str = "fastembed"

    generation_provider: str = "none"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = ""
    openai_compatible_base_url: str = ""
    openai_compatible_api_key: str = ""
    generation_model: str = ""

    max_upload_mb: int = 50
    max_pdf_pages: int = 500
    chunk_size: int = 900
    chunk_overlap: int = 150
    retrieval_top_k: int = 5
    max_retrieval_candidates: int = 100

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"


@lru_cache
def get_settings() -> Settings:
    return Settings()
