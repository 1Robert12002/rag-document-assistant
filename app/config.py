"""Application settings, read from environment variables (or a .env file)."""

from functools import lru_cache
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://rag:rag@localhost:5432/rag"

    # --- LLM ---------------------------------------------------------------
    # "extractive" needs no API key: it answers with the best matching passages.
    llm_provider: Literal["anthropic", "openai", "ollama", "extractive"] = "extractive"
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-opus-5-5"
    anthropic_effort: Literal["low", "medium", "high"] = "low"
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"

    # --- Embeddings --------------------------------------------------------
    embedding_provider: Literal["fastembed", "openai", "ollama", "hash"] = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    # --- Retrieval ---------------------------------------------------------
    chunk_size: int = 900  # characters
    chunk_overlap: int = 150
    top_k: int = 5
    min_score: float = 0.0  # ignore passages less similar than this
    max_upload_mb: int = 25

    # Public demo: index the bundled sample manual on startup and disable uploads/deletes.
    demo_mode: bool = False
    sample_pdf: str = "samples/tx200-manual.pdf"

    @field_validator("database_url")
    @classmethod
    def _use_psycopg_driver(cls, url: str) -> str:
        """Accept plain postgres:// URLs as given by Neon, Render, Heroku and others."""
        for prefix in ("postgres://", "postgresql://"):
            if url.startswith(prefix):
                return "postgresql+psycopg://" + url[len(prefix) :]
        return url


@lru_cache
def get_settings() -> Settings:
    return Settings()
