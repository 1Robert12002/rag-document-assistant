from types import SimpleNamespace

import httpx
import pytest

from app.config import Settings
from app.embeddings import get_embedder
from app.embeddings.hash import HashEmbedder
from app.llm import LLMError, get_llm
from app.llm.anthropic import AnthropicProvider
from app.llm.ollama import OllamaProvider


@pytest.mark.parametrize(
    "provider,cls",
    [
        ("anthropic", "AnthropicProvider"),
        ("openai", "OpenAIProvider"),
        ("ollama", "OllamaProvider"),
        ("extractive", "ExtractiveProvider"),
    ],
)
def test_llm_factory(provider, cls):
    s = Settings(llm_provider=provider, anthropic_api_key="k", openai_api_key="k")
    assert type(get_llm(s)).__name__ == cls


def test_embedder_factory_hash():
    assert isinstance(get_embedder(Settings(embedding_provider="hash")), HashEmbedder)


def test_hash_embedder_is_normalised_and_deterministic():
    e = HashEmbedder(64)
    v = e.embed_query("Supply voltage 24 V")
    assert v == e.embed_documents(["Supply voltage 24 V"])[0]
    assert abs(sum(x * x for x in v) - 1.0) < 1e-9


# ----------------------------------------------------------------- Anthropic


class FakeMessages:
    def __init__(self, response):
        self.response = response
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.response


def anthropic_with(response, model="claude-opus-5-5"):
    p = AnthropicProvider("test-key", model)
    fake = FakeMessages(response)
    p._client = SimpleNamespace(beta=SimpleNamespace(messages=fake))
    return p, fake


def text_response(*parts, stop="end_turn"):
    blocks = [SimpleNamespace(type="thinking", thinking="")]
    blocks += [SimpleNamespace(type="text", text=t) for t in parts]
    return SimpleNamespace(content=blocks, stop_reason=stop)


def test_anthropic_sends_system_messages_and_joins_text():
    p, fake = anthropic_with(text_response("Answer ", "[1]."))
    out = p.complete("SYS", [{"role": "user", "content": "Q"}])
    assert out == "Answer [1]."
    assert fake.kwargs["system"] == "SYS"
    assert fake.kwargs["model"] == "claude-opus-5-5"
    assert fake.kwargs["messages"] == [{"role": "user", "content": "Q"}]
    assert fake.kwargs["output_config"] == {"effort": "low"}
    assert fake.kwargs["fallbacks"] == "default"


def test_anthropic_skips_fallbacks_for_other_models():
    p, fake = anthropic_with(text_response("ok"), model="claude-haiku-5-5")
    p.complete("S", [{"role": "user", "content": "Q"}])
    assert "fallbacks" not in fake.kwargs and "betas" not in fake.kwargs


def test_anthropic_refusal_raises():
    p, _ = anthropic_with(text_response(stop="refusal"))
    with pytest.raises(LLMError):
        p.complete("S", [{"role": "user", "content": "Q"}])


# -------------------------------------------------------------------- Ollama


def test_ollama_posts_chat_and_reads_message():
    seen = {}

    def handler(request: httpx.Request):
        seen["path"] = request.url.path
        seen["json"] = request.read()
        return httpx.Response(200, json={"message": {"role": "assistant", "content": " Hi [1] "}})

    p = OllamaProvider("http://ollama", "llama3.1")
    p._client = httpx.Client(base_url="http://ollama", transport=httpx.MockTransport(handler))
    assert p.complete("SYS", [{"role": "user", "content": "Q"}]) == "Hi [1]"
    assert seen["path"] == "/api/chat"
    assert b'"system"' in seen["json"] and b'"stream":false' in seen["json"].replace(b" ", b"")


def test_ollama_http_error_becomes_llm_error():
    p = OllamaProvider("http://ollama", "m")
    p._client = httpx.Client(
        base_url="http://ollama", transport=httpx.MockTransport(lambda r: httpx.Response(500))
    )
    with pytest.raises(LLMError):
        p.complete("S", [{"role": "user", "content": "Q"}])


@pytest.mark.parametrize(
    "url",
    [
        "postgres://u:p@host/db?sslmode=require",
        "postgresql://u:p@host/db?sslmode=require",
        "postgresql+psycopg://u:p@host/db?sslmode=require",
    ],
)
def test_database_url_is_normalised_to_psycopg(url):
    assert Settings(database_url=url).database_url == (
        "postgresql+psycopg://u:p@host/db?sslmode=require"
    )
