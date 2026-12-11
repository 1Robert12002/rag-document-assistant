import pytest
from pypdf.errors import PdfReadError

from app.ingest.pdf import _clean, extract_pages


def test_extracts_every_page_with_its_number(sample_pdf):
    pages = extract_pages(sample_pdf)
    assert [p.number for p in pages] == [1, 2, 3, 4, 5]
    assert "Safety instructions" in pages[1].text
    assert "Factory reset" in pages[4].text


def test_invalid_pdf_raises():
    with pytest.raises(PdfReadError):
        extract_pages(b"definitely not a pdf")


def test_clean_joins_hyphenated_words_and_collapses_space():
    assert _clean("tempera-\nture   range\n\n\n\nend") == "temperature range\n\nend"
