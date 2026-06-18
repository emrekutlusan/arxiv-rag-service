"""API tests with a FakeEngine — no ML models required.

WHY FakeEngine via dependency_overrides: FastAPI's DI system lets us
replace get_engine() at test time. The full HTTP + validation + metrics
layer is exercised without sentence-transformers or torch installed.

WHY RAG_SKIP_INIT before imports: the module-level assignment runs during
pytest collection, before any fixture creates a TestClient, so the
lifespan never attempts to instantiate RAGEngine.
"""
import os

os.environ["RAG_SKIP_INIT"] = "1"  # must precede app import

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app, get_engine  # noqa: E402


class FakeEngine:
    def ask(self, question: str, k: int = 5) -> dict:
        return {
            "answer": "Transformers use self-attention mechanisms.",
            "citations": ["Attention Is All You Need [1706.03762]"],
            "chunks_used": k,
        }

    def retrieve(self, query: str, k: int = 5) -> list:
        return []


import pytest  # noqa: E402


@pytest.fixture()
def client():
    app.dependency_overrides[get_engine] = lambda: FakeEngine()
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_ask_returns_correct_shape(client):
    resp = client.post("/ask", json={"question": "What is ViT?", "k": 3})
    assert resp.status_code == 200
    body = resp.json()
    assert isinstance(body["answer"], str)
    assert isinstance(body["citations"], list)
    assert body["chunks_used"] == 3


def test_ask_uses_default_k(client):
    resp = client.post("/ask", json={"question": "explain segmentation"})
    assert resp.status_code == 200
    assert resp.json()["chunks_used"] == 5  # default k=5


def test_ask_missing_question_returns_422(client):
    resp = client.post("/ask", json={})
    assert resp.status_code == 422


def test_ask_empty_question_is_accepted(client):
    # Validation accepts empty string — semantic gating belongs in engine
    resp = client.post("/ask", json={"question": ""})
    assert resp.status_code == 200


def test_metrics_endpoint_is_reachable(client):
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "rag_requests_total" in resp.text


def test_successful_ask_increments_counter(client):
    client.post("/ask", json={"question": "test question"})
    resp = client.get("/metrics")
    assert 'status="success"' in resp.text
