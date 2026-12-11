"""Retrieval-augmented generation: ingest PDFs, retrieve passages, answer with citations."""

import re
from dataclasses import dataclass
from html import escape

from app.embeddings import Embedder
from app.ingest.chunker import chunk_pages
from app.ingest.pdf import extract_pages
from app.llm import ChatMessage, LLMProvider
from app.store import DocumentInfo, RetrievedChunk, VectorStore

SYSTEM_PROMPT = """\
You answer questions about technical documents (manuals, specifications) using \
only the numbered sources provided with each question.

Rules:
- Base every statement on the sources. Do not use outside knowledge.
- After each sentence or bullet that uses a source, cite it as [n], e.g. [2] or [1][3].
- If the sources do not contain the answer, say so plainly and do not guess.
- Be concise and precise. Keep units, part numbers and values exactly as written.
- Answer in the language of the question."""

_CITATION = re.compile(r"\[(\d+)\]")


class IngestError(ValueError):
    pass


@dataclass(frozen=True)
class Citation:
    id: int
    document_id: str
    filename: str
    page: int
    snippet: str
    score: float


@dataclass(frozen=True)
class Answer:
    answer: str
    citations: list[Citation]  # the sources the answer actually cites
    sources: list[Citation]  # everything that was retrieved


def build_context(chunks: list[RetrievedChunk]) -> str:
    parts = []
    for i, c in enumerate(chunks, start=1):
        parts.append(
            f'<source id="{i}" document="{escape(c.filename)}" page="{c.page}">\n'
            f"{c.text}\n</source>"
        )
    return "\n\n".join(parts)


def build_user_message(question: str, chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return f"No sources were found for this question.\n\nQuestion: {question}"
    return f"Sources:\n\n{build_context(chunks)}\n\nQuestion: {question}"


def cited_ids(answer: str, n_sources: int) -> list[int]:
    """Source ids referenced as [n] in the answer, in order of first use."""
    seen: list[int] = []
    for m in _CITATION.finditer(answer):
        i = int(m.group(1))
        if 1 <= i <= n_sources and i not in seen:
            seen.append(i)
    return seen


def _snippet(text: str, limit: int = 280) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "…"


class RagService:
    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        llm: LLMProvider,
        chunk_size: int = 900,
        chunk_overlap: int = 150,
        top_k: int = 5,
        min_score: float = 0.0,
    ):
        self.store = store
        self.embedder = embedder
        self.llm = llm
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.min_score = min_score

    def ingest_pdf(self, filename: str, data: bytes) -> DocumentInfo:
        try:
            pages = extract_pages(data)
        except Exception as e:  # pypdf raises many different error types
            raise IngestError(f"Could not read '{filename}' as a PDF.") from e
        if not pages:
            raise IngestError(f"'{filename}' has no extractable text (it may be a scanned image).")
        chunks = chunk_pages(pages, self.chunk_size, self.chunk_overlap)
        embeddings = self.embedder.embed_documents([c.text for c in chunks])
        return self.store.add_document(filename, pages[-1].number, chunks, embeddings)

    def retrieve(self, question: str, document_ids: list[str] | None = None):
        hits = self.store.search(self.embedder.embed_query(question), self.top_k, document_ids)
        # Drop passages that are unrelated to the question (cosine similarity <= min_score).
        return [h for h in hits if h.score > self.min_score]

    def ask(
        self,
        question: str,
        history: list[ChatMessage] | None = None,
        document_ids: list[str] | None = None,
    ) -> Answer:
        chunks = self.retrieve(question, document_ids)
        messages: list[ChatMessage] = [*(history or [])[-6:]]
        messages.append({"role": "user", "content": build_user_message(question, chunks)})
        text = self.llm.complete(SYSTEM_PROMPT, messages)

        sources = [
            Citation(i, c.document_id, c.filename, c.page, _snippet(c.text), round(c.score, 4))
            for i, c in enumerate(chunks, start=1)
        ]
        used = cited_ids(text, len(sources))
        return Answer(text, [sources[i - 1] for i in used], sources)
