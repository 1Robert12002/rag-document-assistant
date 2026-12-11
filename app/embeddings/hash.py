"""A dependency-free bag-of-words embedder.

Not as good as a neural model, but deterministic and instant, which makes it
ideal for tests and CI. It still retrieves sensibly on keyword-heavy questions.
"""

import hashlib
import math

from app.textutil import terms


class HashEmbedder:
    def __init__(self, dim: int = 384):
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        counts: dict[str, int] = {}
        for token in terms(text):
            counts[token] = counts.get(token, 0) + 1
        for token, n in counts.items():
            h = int.from_bytes(hashlib.md5(token.encode()).digest()[:8], "little")
            weight = 1.0 + math.log(n)  # sub-linear term frequency
            vec[h % self.dim] += weight if (h >> 63) == 0 else -weight
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)
