import pytest

from app.ingest.chunker import _split, chunk_pages
from app.ingest.pdf import Page


def test_short_page_is_one_chunk():
    chunks = chunk_pages([Page(1, "Hello world.")], size=100, overlap=10)
    assert [(c.page, c.index, c.text) for c in chunks] == [(1, 0, "Hello world.")]


def test_chunks_never_cross_pages_and_keep_page_numbers():
    pages = [Page(3, "alpha " * 100), Page(7, "beta " * 100)]
    chunks = chunk_pages(pages, size=120, overlap=20)
    assert {c.page for c in chunks} == {3, 7}
    for c in chunks:
        word = "alpha" if c.page == 3 else "beta"
        assert set(c.text.split()) == {word}


def test_chunk_indexes_are_sequential():
    chunks = chunk_pages([Page(1, "x " * 500), Page(2, "y " * 500)], size=100, overlap=10)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"w{i}" for i in range(400))
    pieces = _split(text, size=200, overlap=40)
    assert all(len(p) <= 200 for p in pieces)
    for a, b in zip(pieces, pieces[1:], strict=False):
        assert a.split()[-1] in b  # the end of one chunk reappears in the next


def test_prefers_sentence_boundaries():
    text = "First sentence is here. " * 20
    pieces = _split(text, size=100, overlap=0)
    assert all(p.endswith(".") for p in pieces)


def test_every_word_is_covered():
    text = " ".join(f"token{i}" for i in range(300))
    pieces = _split(text, size=150, overlap=30)
    covered = set(" ".join(pieces).split())
    assert covered == set(text.split())


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1)])
def test_invalid_parameters(size, overlap):
    with pytest.raises(ValueError):
        _split("text", size, overlap)
