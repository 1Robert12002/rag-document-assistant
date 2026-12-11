import httpx

from app.llm.base import ChatMessage, LLMError


class OllamaProvider:
    """A local model served by Ollama (https://ollama.com). Free and offline."""

    name = "ollama"

    def __init__(self, base_url: str, model: str):
        self._client = httpx.Client(base_url=base_url, timeout=300)
        self._model = model

    def complete(self, system: str, messages: list[ChatMessage]) -> str:
        payload = {
            "model": self._model,
            "stream": False,
            "messages": [{"role": "system", "content": system}, *messages],
        }
        try:
            resp = self._client.post("/api/chat", json=payload)
            resp.raise_for_status()
        except httpx.HTTPError as e:
            raise LLMError(f"Ollama error: {e}") from e
        return resp.json()["message"]["content"].strip()
