import anthropic

from app.llm.base import ChatMessage, LLMError

# Models that accept server-side refusal fallbacks (fallbacks="default").
_FALLBACK_MODELS = {
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-5",
    "claude-fable-5-1",
    "claude-fable-5-2",
}


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, api_key: str | None, model: str, effort: str = "low"):
        # With no key, the SDK falls back to ANTHROPIC_API_KEY / `ant auth login`.
        self._client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
        self._model = model
        self._effort = effort

    def complete(self, system: str, messages: list[ChatMessage]) -> str:
        extra = {}
        if self._model in _FALLBACK_MODELS:
            extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
        try:
            response = self._client.beta.messages.create(
                model=self._model,
                max_tokens=16000,
                system=system,
                messages=messages,
                output_config={"effort": self._effort},
                **extra,
            )
        except anthropic.AuthenticationError as e:
            raise LLMError("Anthropic API key is missing or invalid.") from e
        except anthropic.RateLimitError as e:
            raise LLMError("Anthropic rate limit reached, try again shortly.") from e
        except anthropic.APIStatusError as e:
            raise LLMError(f"Anthropic API error {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise LLMError("Could not reach the Anthropic API.") from e

        if response.stop_reason == "refusal":
            raise LLMError("The model declined to answer this question.")
        return "".join(b.text for b in response.content if b.type == "text").strip()
