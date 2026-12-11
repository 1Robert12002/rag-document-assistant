FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE_PATH=/opt/models

WORKDIR /app

COPY pyproject.toml README.md ./
COPY app ./app
COPY samples ./samples
RUN pip install ".[all]"

# Bake the local embedding model into the image so startup needs no download.
# Pass --build-arg PRELOAD_EMBEDDINGS=false to skip (the model then downloads on first use).
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
ARG PRELOAD_EMBEDDINGS=true
RUN mkdir -p /opt/models && if [ "$PRELOAD_EMBEDDINGS" = "true" ]; then \
      python -c "from fastembed import TextEmbedding; TextEmbedding('${EMBEDDING_MODEL}')"; \
    fi

RUN useradd --create-home --uid 1000 app && chown -R app /opt/models
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health')"

# PORT is set by most PaaS hosts (Render, Railway, Fly); default 8000 locally.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
