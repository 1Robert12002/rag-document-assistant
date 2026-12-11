import pytest

from app.llm.extractive import ExtractiveProvider
from app.rag import IngestError, build_user_message, cited_ids
from app.store import RetrievedChunk


def chunk(text, page=1, name="m.pdf"):
    return RetrievedChunk("doc", name, page, text, 0.9)


def test_cited_ids_in_order_without_duplicates_or_out_of_range():
    assert cited_ids("A [2]. B [1][2]. C [9]. D [0].", n_sources=3) == [2, 1]


def test_user_message_numbers_sources_with_page_and_escapes_names():
    msg = build_user_message("Q?", [chunk("one", 4, 'a"b.pdf'), chunk("two", 9)])
    assert '<source id="1" document="a&quot;b.pdf" page="4">' in msg
    assert '<source id="2" document="m.pdf" page="9">' in msg
    assert msg.endswith("Question: Q?")


def test_user_message_without_sources():
    assert "No sources were found" in build_user_message("Q?", [])


def test_ingest_and_ask_cites_the_right_page(service, sample_pdf, fake_llm):
    info = service.ingest_pdf("tx200.pdf", sample_pdf)
    assert info.pages == 5 and info.chunks >= 5

    answer = service.ask("What is the operating temperature range?")

    assert answer.answer == fake_llm.reply
    assert len(answer.citations) == 1
    top = answer.citations[0]
    assert top.filename == "tx200.pdf"
    assert top.page == 2  # the safety page states the operating range
    assert "Operating temperature" in top.snippet
    # The LLM saw the numbered sources and the question.
    system, messages = fake_llm.calls[0]
    assert "cite" in system.lower()
    assert '<source id="1"' in messages[-1]["content"]


def test_history_is_passed_and_trimmed(service, sample_pdf, fake_llm):
    service.ingest_pdf("tx200.pdf", sample_pdf)
    history = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(10)
    ]
    service.ask("How do I factory reset?", history)
    messages = fake_llm.calls[0][1]
    assert [m["content"] for m in messages[:-1]] == [f"m{i}" for i in range(4, 10)]


def test_search_can_be_limited_to_documents(service, sample_pdf):
    a = service.ingest_pdf("a.pdf", sample_pdf)
    service.ingest_pdf("b.pdf", sample_pdf)
    answer = service.ask("Wi-Fi frequency", document_ids=[a.id])
    assert {s.filename for s in answer.sources} == {"a.pdf"}


def test_rejects_non_pdf(service):
    with pytest.raises(IngestError):
        service.ingest_pdf("x.pdf", b"not a pdf")


def test_extractive_provider_quotes_best_matching_sentences():
    msg = build_user_message(
        "What is the supply voltage?",
        [chunk("Weight is 165 g. Supply voltage is 24 V AC."), chunk("The voltage is low.")],
    )
    out = ExtractiveProvider().complete("", [{"role": "user", "content": msg}])
    lines = out.splitlines()
    assert lines[2] == "- Supply voltage is 24 V AC. [1]"
    assert "- The voltage is low. [2]" in lines
    assert "Weight" not in out
    assert cited_ids(out, 2) == [1, 2]


def test_extractive_provider_with_no_sources():
    msg = {"role": "user", "content": build_user_message("Q", [])}
    out = ExtractiveProvider().complete("", [msg])
    assert "couldn't find" in out
