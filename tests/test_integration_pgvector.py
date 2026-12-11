"""Runs against a real PostgreSQL + pgvector. CI starts one as a service container.

Run locally with:
    DATABASE_URL=postgresql+psycopg://rag:rag@localhost:5432/rag pytest -m integration
"""

import os

import pytest
from sqlalchemy import text

from app.embeddings.hash import HashEmbedder
from app.rag import RagService
from app.store import PgVectorStore

pytestmark = pytest.mark.integration


@pytest.fixture
def store():
    url = os.environ.get("DATABASE_URL")
    if not url:
        pytest.skip("DATABASE_URL not set")
    s = PgVectorStore(url, 384)
    s.init_schema()
    with s.engine.begin() as conn:
        conn.execute(text("TRUNCATE chunks, documents"))
    return s


def test_round_trip_and_page_citation(store, sample_pdf, fake_llm):
    svc = RagService(store, HashEmbedder(384), fake_llm, chunk_size=400, chunk_overlap=50)
    doc = svc.ingest_pdf("tx200.pdf", sample_pdf)

    assert [d.id for d in store.list_documents()] == [doc.id]
    assert store.list_documents()[0].chunks == doc.chunks

    answer = svc.ask("What is the operating temperature range?")
    assert answer.citations[0].page == 2
    assert 0 < answer.citations[0].score <= 1


def test_filter_and_delete_cascade(store, sample_pdf, fake_llm):
    svc = RagService(store, HashEmbedder(384), fake_llm)
    a = svc.ingest_pdf("a.pdf", sample_pdf)
    b = svc.ingest_pdf("b.pdf", sample_pdf)

    hits = store.search(HashEmbedder(384).embed_query("factory reset"), 5, [b.id])
    assert hits and {h.document_id for h in hits} == {b.id}

    assert store.delete_document(a.id)
    assert not store.delete_document(a.id)
    with store.engine.connect() as conn:
        n = conn.execute(
            text("SELECT count(*) FROM chunks WHERE document_id = :d"), {"d": a.id}
        ).scalar()
    assert n == 0
