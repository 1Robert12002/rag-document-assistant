class OpenAIEmbedder:
    def __init__(self, api_key: str | None, model: str, dim: int):
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key)
        self._model = model
        self.dim = dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), 100):
            resp = self._client.embeddings.create(
                model=self._model, input=texts[i : i + 100], dimensions=self.dim
            )
            out.extend(d.embedding for d in resp.data)
        return out

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
