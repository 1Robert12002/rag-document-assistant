from typing import Literal, Protocol, TypedDict


class ChatMessage(TypedDict):
    role: Literal["user", "assistant"]
    content: str


class LLMError(RuntimeError):
    """Raised when a provider cannot produce an answer."""


class LLMProvider(Protocol):
    name: str

    def complete(self, system: str, messages: list[ChatMessage]) -> str: ...
