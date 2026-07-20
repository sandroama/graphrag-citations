"""FastAPI smoke tests via in-process TestClient."""

from fastapi.testclient import TestClient

from graphrag.api.main import app

client = TestClient(app)


def test_health_returns_ok():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_load_then_ask():
    r = client.post(
        "/v1/load",
        json={
            "docs": [
                {"doc_id": "d1", "text": "Apple Inc. depends on TSMC for silicon."},
                {"doc_id": "d2", "text": "NVIDIA Corp. depends on TSMC for GPUs."},
            ]
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["n_docs"] == 2
    assert body["n_triples"] >= 1

    r2 = client.post(
        "/v1/ask",
        json={"question": "Which companies depend on TSMC?", "top_k": 5},
    )
    assert r2.status_code == 200
    body = r2.json()
    assert "claims" in body
    assert "unsupported_rate" in body
