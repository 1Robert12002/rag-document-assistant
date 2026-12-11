import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.llm import LLMError
from app.main import create_app


@pytest.fixture
def client(service):
    with TestClient(create_app(service, Settings(max_upload_mb=1))) as c:
        yield c


def upload(client, data, name="tx200.pdf"):
    return client.post("/api/documents", files={"file": (name, data, "application/pdf")})


def test_health(client):
    assert client.get("/api/health").json() == {"status": "ok", "llm": "fake"}


def test_index_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Document Assistant" in r.text


def test_upload_list_chat_delete(client, sample_pdf):
    r = upload(client, sample_pdf)
    assert r.status_code == 201
    doc = r.json()
    assert doc["filename"] == "tx200.pdf" and doc["pages"] == 5

    assert [d["id"] for d in client.get("/api/documents").json()] == [doc["id"]]

    r = client.post("/api/chat", json={"question": "What is the operating temperature range?"})
    assert r.status_code == 200
    body = r.json()
    assert body["citations"][0]["page"] == 2
    assert len(body["sources"]) == 3

    assert client.delete(f"/api/documents/{doc['id']}").status_code == 204
    assert client.get("/api/documents").json() == []
    assert client.delete(f"/api/documents/{doc['id']}").status_code == 404


def test_upload_strips_directories_from_filename(client, sample_pdf):
    assert upload(client, sample_pdf, "../../etc/manual.pdf").json()["filename"] == "manual.pdf"


def test_rejects_non_pdf_extension(client):
    assert upload(client, b"hello", "notes.txt").status_code == 415


def test_rejects_unreadable_pdf(client):
    r = upload(client, b"garbage", "broken.pdf")
    assert r.status_code == 422 and "Could not read" in r.json()["detail"]


def test_rejects_too_large_file(client):
    assert upload(client, b"0" * (1024 * 1024 + 10)).status_code == 413


def test_chat_validates_input(client):
    assert client.post("/api/chat", json={"question": ""}).status_code == 422
    assert client.post("/api/chat", json={"question": "x" * 2001}).status_code == 422


def test_llm_errors_become_502(client, service):
    def boom(system, messages):
        raise LLMError("API key is missing")

    service.llm.complete = boom
    r = client.post("/api/chat", json={"question": "anything"})
    assert r.status_code == 502 and r.json()["detail"] == "API key is missing"
