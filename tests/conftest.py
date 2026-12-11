import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from app.embeddings.hash import HashEmbedder  # noqa: E402
from app.rag import RagService  # noqa: E402
from app.store import InMemoryVectorStore  # noqa: E402


class FakeLLM:
    """Records what it was asked and replies with a canned answer."""

    name = "fake"

    def __init__(self, reply: str = "The range is 0 °C to 40 °C [1]."):
        self.reply = reply
        self.calls: list[tuple[str, list]] = []

    def complete(self, system, messages):
        self.calls.append((system, messages))
        return self.reply


@pytest.fixture(scope="session")
def sample_pdf(tmp_path_factory) -> bytes:
    from make_sample_pdf import build

    path = build(tmp_path_factory.mktemp("pdf") / "tx200.pdf")
    return path.read_bytes()


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def service(fake_llm) -> RagService:
    return RagService(
        InMemoryVectorStore(),
        HashEmbedder(384),
        fake_llm,
        chunk_size=400,
        chunk_overlap=50,
        top_k=3,
    )
