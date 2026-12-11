"""Split page text into overlapping chunks that never cross a page boundary.

Keeping every chunk inside one page is what lets an answer cite an exact page.
"""

from collections.abc import Iterable
from dataclasses import dataclass

from app.ingest.pdf import Page


@dataclass(frozen=True)
class Chunk:
    page: int
    index: int  # position of the chunk within the document
    text: str


def _split(text: str, size: int, overlap: int) -> list[str]:
    if size <= 0:
        raise ValueError("chunk size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than the chunk size")

    pieces: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            # Prefer to break at a paragraph, then a sentence, then a space.
            window = text[start:end]
            for sep in ("\n\n", ". ", "\n", " "):
                cut = window.rfind(sep)
                if cut > size // 2:
                    end = start + cut + len(sep)
                    break
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= n:
            break
        next_start = end - overlap
        # Snap the overlap to a word boundary so chunks don't start mid-word.
        space = text.find(" ", next_start, end)
        start = space + 1 if space != -1 else next_start
    return pieces


def chunk_pages(pages: Iterable[Page], size: int = 900, overlap: int = 150) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in pages:
        for piece in _split(page.text, size, overlap):
            chunks.append(Chunk(page=page.number, index=len(chunks), text=piece))
    return chunks
