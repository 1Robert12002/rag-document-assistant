"""FastAPI application: REST API + a small chat UI served from /."""

import logging
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.llm import LLMError
from app.rag import IngestError, RagService

log = logging.getLogger("rag")
STATIC_DIR = Path(__file__).parent / "static"


def build_service(settings: Settings) -> RagService:
    from app.embeddings import get_embedder
    from app.llm import get_llm
    from app.store import PgVectorStore

    store = PgVectorStore(settings.database_url, settings.embedding_dim)
    store.init_schema()
    return RagService(
        store,
        get_embedder(settings),
        get_llm(settings),
        settings.chunk_size,
        settings.chunk_overlap,
        settings.top_k,
        settings.min_score,
    )


def seed_sample(svc: RagService, path: Path) -> None:
    """Index the sample manual once, so a fresh demo has something to ask about."""
    if svc.store.list_documents() or not path.exists():
        return
    info = svc.ingest_pdf(path.name, path.read_bytes())
    log.info("Seeded demo document %s (%d chunks)", info.filename, info.chunks)


# ----------------------------------------------------------------- schemas --


class DocumentOut(BaseModel):
    id: str
    filename: str
    pages: int
    chunks: int
    created_at: datetime


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=20_000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2_000)
    history: list[Turn] = Field(default_factory=list, max_length=20)
    document_ids: list[str] | None = None


class CitationOut(BaseModel):
    id: int
    document_id: str
    filename: str
    page: int
    snippet: str
    score: float


class ChatResponse(BaseModel):
    answer: str
    citations: list[CitationOut]
    sources: list[CitationOut]


# --------------------------------------------------------------------- app --


def get_rag(request: Request) -> RagService:
    return request.app.state.rag


Rag = Annotated[RagService, Depends(get_rag)]


def create_app(service: RagService | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, "rag", None) is None:
            app.state.rag = build_service(settings)
        if settings.demo_mode:
            seed_sample(app.state.rag, Path(settings.sample_pdf))
        yield

    app = FastAPI(
        title="RAG Document Assistant",
        description="Ask questions about PDF manuals and specs; answers cite pages.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.rag = service

    def require_writable():
        if settings.demo_mode:
            raise HTTPException(403, "Uploads and deletes are disabled in the public demo.")

    @app.get("/api/health")
    def health(svc: Rag):
        return {"status": "ok", "llm": svc.llm.name, "read_only": settings.demo_mode}

    @app.get("/api/documents", response_model=list[DocumentOut])
    def list_documents(svc: Rag):
        return [asdict(d) for d in svc.store.list_documents()]

    @app.post("/api/documents", response_model=DocumentOut, status_code=201)
    async def upload_document(file: UploadFile, svc: Rag):
        require_writable()
        name = Path(file.filename or "document.pdf").name
        if not name.lower().endswith(".pdf"):
            raise HTTPException(415, "Only PDF files are supported.")
        data = await file.read(settings.max_upload_mb * 1024 * 1024 + 1)
        if len(data) > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(413, f"File is larger than {settings.max_upload_mb} MB.")
        try:
            info = await run_in_threadpool(svc.ingest_pdf, name, data)
        except IngestError as e:
            raise HTTPException(422, str(e)) from e
        log.info("Ingested %s: %d pages, %d chunks", name, info.pages, info.chunks)
        return asdict(info)

    @app.delete("/api/documents/{document_id}", status_code=204)
    def delete_document(document_id: str, svc: Rag):
        require_writable()
        if not svc.store.delete_document(document_id):
            raise HTTPException(404, "Document not found.")

    @app.post("/api/chat", response_model=ChatResponse)
    async def chat(req: ChatRequest, svc: Rag):
        history = [t.model_dump() for t in req.history]
        try:
            answer = await run_in_threadpool(svc.ask, req.question, history, req.document_ids)
        except LLMError as e:
            raise HTTPException(502, str(e)) from e
        return {
            "answer": answer.answer,
            "citations": [asdict(c) for c in answer.citations],
            "sources": [asdict(c) for c in answer.sources],
        }

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
