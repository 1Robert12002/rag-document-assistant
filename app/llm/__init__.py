"""Pluggable chat backends. Pick one with LLM_PROVIDER."""

from app.config import Settings
from app.llm.base import ChatMessage, LLMError, LLMProvider


def get_llm(settings: Settings) -> LLMProvider:
    provider = settings.llm_provider
    if provider == "anthropic":
        from app.llm.anthropic import AnthropicProvider

        return AnthropicProvider(
            settings.anthropic_api_key, settings.anthropic_model, settings.anthropic_effort
        )
    if provider == "openai":
        from app.llm.openai import OpenAIProvider

        return OpenAIProvider(settings.openai_api_key, settings.openai_model)
    if provider == "ollama":
        from app.llm.ollama import OllamaProvider

        return OllamaProvider(settings.ollama_base_url, settings.ollama_model)
    if provider == "extractive":
        from app.llm.extractive import ExtractiveProvider

        return ExtractiveProvider()
    raise ValueError(f"Unknown LLM provider: {provider}")


__all__ = ["ChatMessage", "LLMError", "LLMProvider", "get_llm"]
