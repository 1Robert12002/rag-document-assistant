import openai

from app.llm.base import ChatMessage, LLMError


class OpenAIProvider:
    name = "openai"

    def __init__(self, api_key: str | None, model: str):
        self._client = openai.OpenAI(api_key=api_key)
        self._model = model

    def complete(self, system: str, messages: list[ChatMessage]) -> str:
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[{"role": "system", "content": system}, *messages],
            )
        except openai.OpenAIError as e:
            raise LLMError(f"OpenAI error: {e}") from e
        return (response.choices[0].message.content or "").strip()
