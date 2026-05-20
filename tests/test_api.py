import os

os.environ.setdefault("OPENAI_API_KEY", "test-key")

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app, state  # noqa: E402


client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "vector_store_loaded" in body


def test_query_without_index_returns_409():
    state.agent = None
    state.vector_store = None
    r = client.post("/query", json={"question": "What is this?"})
    assert r.status_code == 409


def test_clear_session():
    r = client.delete("/sessions/does-not-exist")
    assert r.status_code == 200
    assert r.json()["status"] == "cleared"
