"""Storage for documents and their embedded chunks.

`PgVectorStore` is the real implementation (PostgreSQL + pgvector).
`InMemoryVectorStore` has the same interface and backs the unit tests.
"""

import math
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    delete,
    func,
    select,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from app.ingest.chunker import Chunk


@dataclass(frozen=True)
class DocumentInfo:
    id: str
    filename: str
    pages: int
    chunks: int
    created_at: datetime


@dataclass(frozen=True)
class RetrievedChunk:
    document_id: str
    filename: str
    page: int
    text: str
    score: float  # cosine similarity, higher is better


class VectorStore(Protocol):
    def add_document(
        self, filename: str, pages: int, chunks: list[Chunk], embeddings: list[list[float]]
    ) -> DocumentInfo: ...

    def list_documents(self) -> list[DocumentInfo]: ...

    def delete_document(self, document_id: str) -> bool: ...

    def search(
        self, embedding: list[float], k: int, document_ids: list[str] | None = None
    ) -> list[RetrievedChunk]: ...


# --------------------------------------------------------------------------- #
# PostgreSQL + pgvector
# --------------------------------------------------------------------------- #


def make_models(dim: int):
    """Build ORM classes with an embedding column of the configured size."""

    class Base(DeclarativeBase):
        pass

    class DocumentRow(Base):
        __tablename__ = "documents"
        id: Mapped[str] = mapped_column(String(36), primary_key=True)
        filename: Mapped[str] = mapped_column(String(255))
        pages: Mapped[int] = mapped_column(Integer)
        created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    class ChunkRow(Base):
        __tablename__ = "chunks"
        id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
        document_id: Mapped[str] = mapped_column(
            ForeignKey("documents.id", ondelete="CASCADE"), index=True
        )
        chunk_index: Mapped[int] = mapped_column(Integer)
        page: Mapped[int] = mapped_column(Integer)
        content: Mapped[str] = mapped_column(Text)
        embedding = mapped_column(Vector(dim))

    return Base, DocumentRow, ChunkRow


class PgVectorStore:
    def __init__(self, database_url: str, dim: int):
        self.engine = create_engine(database_url, pool_pre_ping=True)
        self._session = sessionmaker(self.engine, expire_on_commit=False)
        self.Base, self.Document, self.Chunk = make_models(dim)

    def init_schema(self) -> None:
        with self.engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        self.Base.metadata.create_all(self.engine)
        with self.engine.begin() as conn:
            # HNSW index for fast approximate nearest-neighbour search on cosine distance.
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw "
                    "ON chunks USING hnsw (embedding vector_cosine_ops)"
                )
            )

    def _info(self, s: Session, doc) -> DocumentInfo:
        n = s.scalar(select(func.count()).where(self.Chunk.document_id == doc.id))
        return DocumentInfo(doc.id, doc.filename, doc.pages, n or 0, doc.created_at)

    def add_document(self, filename, pages, chunks, embeddings):
        doc_id = str(uuid.uuid4())
        with self._session.begin() as s:
            doc = self.Document(
                id=doc_id, filename=filename, pages=pages, created_at=datetime.now(UTC)
            )
            s.add(doc)
            s.flush()  # the document row must exist before its chunks reference it
            s.add_all(
                self.Chunk(
                    document_id=doc_id,
                    chunk_index=c.index,
                    page=c.page,
                    content=c.text,
                    embedding=e,
                )
                for c, e in zip(chunks, embeddings, strict=True)
            )
        return DocumentInfo(doc_id, filename, pages, len(chunks), doc.created_at)

    def list_documents(self):
        with self._session() as s:
            docs = s.scalars(select(self.Document).order_by(self.Document.created_at.desc()))
            return [self._info(s, d) for d in docs]

    def delete_document(self, document_id):
        with self._session.begin() as s:
            s.execute(delete(self.Chunk).where(self.Chunk.document_id == document_id))
            res = s.execute(delete(self.Document).where(self.Document.id == document_id))
            return res.rowcount > 0

    def search(self, embedding, k, document_ids=None):
        distance = self.Chunk.embedding.cosine_distance(embedding)
        stmt = (
            select(self.Chunk, self.Document.filename, distance.label("distance"))
            .join(self.Document, self.Document.id == self.Chunk.document_id)
            .order_by(distance)
            .limit(k)
        )
        if document_ids:
            stmt = stmt.where(self.Chunk.document_id.in_(document_ids))
        with self._session() as s:
            return [
                RetrievedChunk(c.document_id, fn, c.page, c.content, 1.0 - float(d))
                for c, fn, d in s.execute(stmt)
            ]


# --------------------------------------------------------------------------- #
# In-memory (tests)
# --------------------------------------------------------------------------- #


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


class InMemoryVectorStore:
    def __init__(self):
        self._docs: dict[str, DocumentInfo] = {}
        self._chunks: list[tuple[str, Chunk, list[float]]] = []

    def add_document(self, filename, pages, chunks, embeddings):
        info = DocumentInfo(str(uuid.uuid4()), filename, pages, len(chunks), datetime.now(UTC))
        self._docs[info.id] = info
        self._chunks.extend((info.id, c, e) for c, e in zip(chunks, embeddings, strict=True))
        return info

    def list_documents(self):
        return sorted(self._docs.values(), key=lambda d: d.created_at, reverse=True)

    def delete_document(self, document_id):
        if document_id not in self._docs:
            return False
        del self._docs[document_id]
        self._chunks = [t for t in self._chunks if t[0] != document_id]
        return True

    def search(self, embedding, k, document_ids=None):
        hits = [
            RetrievedChunk(
                doc_id, self._docs[doc_id].filename, c.page, c.text, _cosine(embedding, e)
            )
            for doc_id, c, e in self._chunks
            if not document_ids or doc_id in document_ids
        ]
        return sorted(hits, key=lambda h: h.score, reverse=True)[:k]
