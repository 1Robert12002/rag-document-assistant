# RAG Document Assistant

[![CI](https://github.com/1Robert12002/rag-document-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/1Robert12002/rag-document-assistant/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Chat with your PDF manuals and technical specifications. Upload a PDF, ask a question, and
get an answer that cites the **document and page number** each statement comes from.

Built with **FastAPI**, **PostgreSQL + pgvector**, and a **pluggable LLM layer** (Claude API,
OpenAI, or a local model through Ollama). Runs with one `docker compose up`, and even works
with no API key at all.

**Live demo:** <https://rag-document-assistant-x5tm.onrender.com> (read-only, preloaded with a
sample manual, no-key mode; the free instance sleeps when idle, so the first load can take a
minute).

![Screenshot of the chat UI answering a question with page citations](docs/screenshot.png)

## Features

- **Page-accurate citations.** Chunks never cross a page boundary, so every retrieved passage
  maps to exactly one page. Answers mark sources inline (`tx200-manual.pdf p.5`) and list the
  quoted passages underneath.
- **Swap the LLM with one variable.** `LLM_PROVIDER=anthropic | openai | ollama | extractive`.
  The `extractive` mode needs no key: it quotes the best matching sentences, which keeps a
  public demo free.
- **Local embeddings by default.** [fastembed](https://github.com/qdrant/fastembed) runs the
  `bge-small-en-v1.5` ONNX model on the CPU, so indexing costs nothing. OpenAI and Ollama
  embeddings are one setting away.
- **Vector search in Postgres.** pgvector with an HNSW index on cosine distance; no separate
  vector database to run.
- **Scope questions to documents.** Tick documents in the sidebar to search only those.
- **Conversation memory.** The last few turns are sent along, so follow-up questions work.
- **Tested and CI'd.** Unit tests, integration tests against a real pgvector container, lint,
  and a Docker build on every push.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
        A[PDF upload] --> B[pypdf: text per page]
        B --> C[Chunker: overlapping chunks<br/>inside one page]
        C --> D[Embedder<br/>fastembed / OpenAI / Ollama]
    end
    D --> E[(PostgreSQL + pgvector<br/>documents, chunks, HNSW index)]

    subgraph Ask
        Q[Question] --> QE[Embed question]
        QE --> R[Top-k cosine search]
        E --> R
        R --> P[Prompt with numbered sources<br/>file + page]
        P --> L[LLM provider<br/>Claude / OpenAI / Ollama / extractive]
        L --> X[Answer with n markers]
        X --> M[Map markers to file + page]
    end
```

| Layer | Module | Notes |
|---|---|---|
| API + UI | `app/main.py`, `app/static/` | FastAPI, OpenAPI docs at `/docs`, plain HTML/JS chat UI |
| RAG pipeline | `app/rag.py` | Retrieval, prompt construction, citation parsing |
| Ingestion | `app/ingest/` | Page extraction and page-bounded chunking |
| Embeddings | `app/embeddings/` | `fastembed` (default), `openai`, `ollama`, `hash` (tests) |
| LLMs | `app/llm/` | `anthropic`, `openai`, `ollama`, `extractive` |
| Storage | `app/store.py` | `PgVectorStore` (SQLAlchemy + pgvector) and an in-memory store for tests |

Every provider implements a small `Protocol` (`complete(system, messages)` or
`embed_documents / embed_query`), so adding a new backend is one file plus one line in the
factory.

## Quick start (Docker)

```bash
git clone https://github.com/1Robert12002/rag-document-assistant.git
cd rag-document-assistant
cp .env.example .env          # optional: choose an LLM provider and add a key
docker compose up --build
```

Open <http://localhost:8000>, upload `samples/tx200-manual.pdf` (a small fictional manual),
and ask *"How do I reset the thermostat to factory settings?"*.

### Choosing an LLM

| Provider | `.env` settings | Cost |
|---|---|---|
| None (default) | `LLM_PROVIDER=extractive` | Free, quotes passages instead of writing an answer |
| Claude | `LLM_PROVIDER=anthropic`, `ANTHROPIC_API_KEY=...` (model: `ANTHROPIC_MODEL`, default `claude-opus-5-5`) | Pay per token |
| OpenAI | `LLM_PROVIDER=openai`, `OPENAI_API_KEY=...` | Pay per token |
| Ollama (local) | `LLM_PROVIDER=ollama`, `OLLAMA_MODEL=llama3.1` | Free, runs on your machine |

For Ollama, either run it on your host (`ollama pull llama3.1`) or start the bundled container
with `docker compose --profile ollama up`, pull the model with
`docker compose exec ollama ollama pull llama3.1`, and set `OLLAMA_BASE_URL=http://ollama:11434`.

## Local development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all,dev]"
docker compose up -d db                   # just the database
uvicorn app.main:app --reload
```

### Tests

```bash
pytest                                    # unit tests, no database needed
pytest -m integration                     # against Postgres + pgvector (needs DATABASE_URL)
ruff check . && ruff format --check .
```

The unit tests use an in-memory vector store, a deterministic hashing embedder and a fake LLM,
so they run in about two seconds with no network. The integration tests exercise the real
`PgVectorStore`, including the HNSW index, document filters and cascading deletes.

## CI/CD

`.github/workflows/ci.yml` runs on every push and pull request:

1. **lint**: `ruff check` and `ruff format --check`
2. **test**: unit tests with coverage, then integration tests against a `pgvector/pgvector:pg16`
   service container
3. **docker**: builds the production image (with layer caching) once lint and tests pass

## Deploying a demo

The repository ships a [Render Blueprint](render.yaml) for a free public demo. In demo mode
(`DEMO_MODE=true`) the app indexes the bundled sample manual on startup and turns off uploads
and deletes, so strangers can't fill the database. It answers in the no-key extractive mode,
so it costs nothing to run.

1. **Database:** create a free Postgres project on [Neon](https://neon.com) and copy its
   connection string. pgvector is available there, and the app runs `CREATE EXTENSION vector`
   itself. Plain `postgres://` / `postgresql://` URLs are accepted as they are.
2. **App:** on [Render](https://render.com), choose *New > Blueprint*, pick this repository, and
   paste the Neon connection string as `DATABASE_URL` when asked.
3. Free instances sleep when idle, so the first request after a pause takes a little while.

The image is a standard container that listens on `$PORT`, so it also runs on Fly.io, Railway,
Azure Container Apps and similar hosts.

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/health` | Status and active LLM provider |
| `GET` | `/api/documents` | List indexed documents |
| `POST` | `/api/documents` | Upload a PDF (`multipart/form-data`, field `file`) |
| `DELETE` | `/api/documents/{id}` | Remove a document and its chunks |
| `POST` | `/api/chat` | `{"question": "...", "history": [...], "document_ids": [...]}` |

Example (the answer text below is illustrative; with `LLM_PROVIDER=anthropic` it is written by Claude):

```bash
curl -F file=@samples/tx200-manual.pdf localhost:8000/api/documents
curl localhost:8000/api/chat -H 'content-type: application/json' \
     -d '{"question": "What Wi-Fi bands are supported?"}'
```

```json
{
  "answer": "Only 2.4 GHz Wi-Fi (802.11 b/g/n) is supported [1].",
  "citations": [{"id": 1, "filename": "tx200-manual.pdf", "page": 3, "snippet": "...", "score": 0.83}],
  "sources": ["... every retrieved passage ..."]
}
```

## Design decisions

- **Page-bounded chunks over cross-page chunks.** Slightly more chunks, but a citation can
  always name a single page, which is the point of the app.
- **Postgres over a dedicated vector DB.** One service to run and back up; pgvector's HNSW
  index is fast enough for thousands of manuals.
- **Answers only from sources.** The system prompt forbids outside knowledge and asks the model
  to say when the documents don't contain the answer; citations the model invents (ids that
  were not retrieved) are dropped.
- **Synchronous ingestion.** Simple and fine for documents up to the upload limit; a task queue
  would be the next step for very large PDFs.

## Roadmap

- OCR for scanned PDFs (pages without a text layer are currently skipped)
- Streaming answers over Server-Sent Events
- Hybrid search (pgvector + Postgres full-text) and a re-ranker
- A small evaluation set to measure retrieval accuracy when tuning chunk size and `top_k`

## License

MIT
