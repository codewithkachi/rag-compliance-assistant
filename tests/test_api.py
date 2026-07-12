from fastapi.testclient import TestClient

import ragc.api as api_module
from ragc.pipeline import RagPipeline
from ragc.retrieval import HybridRetriever


def make_client(store):
    api_module._state["pipeline"] = RagPipeline(HybridRetriever(store))
    return TestClient(api_module.app)


def test_health(store):
    client = make_client(store)
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["chunks"] > 0


def test_ask_returns_citations(store):
    client = make_client(store)
    resp = client.post("/ask", json={"question": "How long is a first aid at work certificate valid?"})
    assert resp.status_code == 200
    body = resp.json()
    assert not body["refused"]
    assert body["citations"]
    assert body["retrieval"]


def test_ask_validates_length(store):
    client = make_client(store)
    assert client.post("/ask", json={"question": "hi"}).status_code == 422
