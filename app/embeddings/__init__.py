"""Pluggable embedding backends. Pick one with EMBEDDING_PROVIDER."""

from app.config import Settings
from app.embeddings.base import Embedder


def get_embedder(settings: Settings) -> Embedder:
    provider = settings.embedding_provider
    if provider == "fastembed":
        from app.embeddings.fastembed import FastEmbedEmbedder

        return FastEmbedEmbedder(settings.embedding_model, settings.embedding_dim)
    if provider == "openai":
        from app.embeddings.openai import OpenAIEmbedder

        return OpenAIEmbedder(
            settings.openai_api_key, settings.embedding_model, settings.embedding_dim
        )
    if provider == "ollama":
        from app.embeddings.ollama import OllamaEmbedder

        return OllamaEmbedder(
            settings.ollama_base_url, settings.embedding_model, settings.embedding_dim
        )
    if provider == "hash":
        from app.embeddings.hash import HashEmbedder

        return HashEmbedder(settings.embedding_dim)
    raise ValueError(f"Unknown embedding provider: {provider}")


__all__ = ["Embedder", "get_embedder"]
