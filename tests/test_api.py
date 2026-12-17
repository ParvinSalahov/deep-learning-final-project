import os
import pytest
from fastapi.testclient import TestClient

os.environ["INFERENCE_API_KEY"] = "test-key"

from src.api.app import app, STATE

@pytest.fixture(autouse=True)
def mock_bundle():
    import faiss, numpy as np
    rng = np.random.default_rng(0)
    embs = rng.normal(size=(51, 128)).astype(np.float32)
    faiss.normalize_L2(embs)
    embs[0] = 0
    idx = faiss.IndexFlatIP(128)
    idx.add(embs)
    STATE.update({
        "ready": True,
        "version": "test-v1",
        "index": idx,
        "product_ids": ["0"] + [f"P{i:03d}" for i in range(1, 51)],
        "id_to_idx": {f"P{i:03d}": i for i in range(1, 51)},
        "item_embeddings": embs,
        "popular_ids": [f"P{i:03d}" for i in range(1, 21)],
    })

client = TestClient(app)
HEADERS = {"X-API-Key": "test-key"}

def test_auth_required():
    r = client.post("/recommend", json={})
    assert r.status_code == 401

def test_guest_fallback():
    r = client.post("/recommend", json={"top_k": 12}, headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert len(body["product_ids"]) == 12
    assert body["fallback"] is True

def test_history_and_favorites():
    r = client.post("/recommend", json={"history_ids": ["P001", "P002"], "favorite_ids": ["P003"], "top_k": 12}, headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert len(body["product_ids"]) == 12
    assert len(set(body["product_ids"])) == 12
    assert body["fallback"] is False

def test_similar_excludes_self():
    r = client.get("/similar/P005?top_k=12", headers=HEADERS)
    assert r.status_code == 200
    assert "P005" not in r.json()["product_ids"]
    assert len(r.json()["product_ids"]) == 12