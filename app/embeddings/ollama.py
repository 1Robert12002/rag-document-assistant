import httpx


class OllamaEmbedder:
    def __init__(self, base_url: str, model: str, dim: int):
        self._client = httpx.Client(base_url=base_url, timeout=120)
        self._model = model
        self.dim = dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        resp = self._client.post("/api/embed", json={"model": self._model, "input": texts})
        resp.raise_for_status()
        return resp.json()["embeddings"]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
