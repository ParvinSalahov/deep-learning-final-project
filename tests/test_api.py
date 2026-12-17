from fastapi.testclient import TestClient
import pytest

from src.api.app import app
from test_inference import recommender  # shared tiny PyTorch/FAISS fixture
from reranker import Reranker


@pytest.fixture()
def client(monkeypatch, recommender):
    monkeypatch.setenv("INFERENCE_API_KEY", "test-key")
    recommender.reranker = Reranker([0, 0, 0], [1, 1, 1]).eval()
    app.state.model = recommender
    app.state.version = "tiny"
    return TestClient(app, headers={"X-API-Key": "test-key"})


def test_auth_required(client):
    assert TestClient(app).post("/recommend", json={}).status_code == 401


def test_guest_fallback(client):
    body = client.post("/recommend", json={}).json()
    assert body["fallback"] and body["method"] == "trending"
    assert body["product_ids"]


@pytest.mark.parametrize("signals,route", [
    ({"history_ids": ["1001", "1002"]}, "shopper_tower"),
    ({"favorite_ids": ["1003"]}, "preference_encoder"),
])
def test_neural_comparison(client, signals, route):
    calls = []
    app.state.model.reranker.register_forward_hook(lambda *args: calls.append(1))
    result = client.post("/compare", json=signals).json()
    assert result["route"] == route
    assert calls == [1]
    assert set(result["reranked"]["product_ids"]) == set(result["retrieval"]["product_ids"])
    assert result["reranked"]["latency_ms"] > result["retrieval"]["latency_ms"]


def test_similar_excludes_self(client):
    result = client.get("/similar/1001?top_k=3").json()
    assert "1001" not in result["product_ids"]
    assert len(result["product_ids"]) == 3


def test_unknown_product(client):
    assert client.post("/recommend", json={"favorite_ids": ["123"]}).status_code == 422
    assert client.get("/similar/123").status_code == 404
