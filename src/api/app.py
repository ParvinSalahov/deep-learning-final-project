import os
import json
import time
from pathlib import Path
from typing import List, Optional

import faiss
import numpy as np
from fastapi import FastAPI, Header, HTTPException, Depends
from pydantic import BaseModel, Field

BUNDLE_DIR = Path(os.getenv("MODEL_BUNDLE_DIR", "bundle/synthetic"))
API_KEY = os.getenv("INFERENCE_API_KEY", "dev-secret-change-me")

app = FastAPI(title="Fashion RecSys Inference API", version="1.0.0")

STATE = {
    "ready": False,
    "version": "unknown",
    "index": None,
    "product_ids": [],
    "id_to_idx": {},
    "item_embeddings": None,
    "popular_ids": [],
}


def verify_key(x_api_key: Optional[str] = Header(default=None)):
    if not API_KEY or x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


@app.on_event("startup")
def load_bundle():
    manifest_path = BUNDLE_DIR / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        STATE["version"] = manifest.get("version", "v1")
    else:
        STATE["version"] = "synthetic-v1"

    ids_path = BUNDLE_DIR / "product_ids.json"
    if ids_path.exists():
        product_ids = json.loads(ids_path.read_text(encoding="utf-8"))
    else:
        product_ids = [str(x) for x in np.load(BUNDLE_DIR / "idx_to_article.npy").tolist()]

    STATE["product_ids"] = product_ids
    STATE["id_to_idx"] = {pid: i for i, pid in enumerate(product_ids) if i > 0}

    emb = np.load(BUNDLE_DIR / "item_embeddings.npy").astype(np.float32)
    faiss.normalize_L2(emb)
    STATE["item_embeddings"] = emb

    index_path = BUNDLE_DIR / "faiss_hnsw.index"
    if not index_path.exists():
        index_path = BUNDLE_DIR / "faiss_exact.index"
    idx = faiss.read_index(str(index_path))
    if hasattr(idx, "hnsw"):
        idx.hnsw.efSearch = int(os.getenv("HNSW_EF_SEARCH", "1024"))
    STATE["index"] = idx

    pop_path = BUNDLE_DIR / "popularity_top200.npy"
    if pop_path.exists():
        pop_indices = np.load(pop_path).tolist()
        STATE["popular_ids"] = [product_ids[i] for i in pop_indices if 0 < i < len(product_ids)]
    else:
        STATE["popular_ids"] = [p for p in product_ids[1:201]]

    STATE["ready"] = True


class RecommendRequest(BaseModel):
    history_ids: List[str] = Field(default_factory=list, max_length=50)
    favorite_ids: List[str] = Field(default_factory=list, max_length=50)
    styles: List[str] = Field(default_factory=list, max_length=20)
    top_k: int = Field(default=12, ge=1, le=50)
    mode: str = Field(default="retrieval")


class RecommendResponse(BaseModel):
    product_ids: List[str]
    method: str
    model_version: str
    fallback: bool
    latency_ms: float


def build_query_vector(history_ids: List[str], favorite_ids: List[str]) -> Optional[np.ndarray]:
    seen = [STATE["id_to_idx"][p] for p in (history_ids + favorite_ids) if p in STATE["id_to_idx"]]
    if not seen:
        return None
    vec = STATE["item_embeddings"][seen].mean(axis=0, keepdims=True)
    norm = np.linalg.norm(vec, axis=1, keepdims=True) + 1e-12
    return (vec / norm).astype(np.float32)


def retrieve_ids(query_vec: np.ndarray, k: int, exclude_ids: Optional[set] = None) -> List[str]:
    exclude_ids = exclude_ids or set()
    fetch_k = min(k + len(exclude_ids) + 20, len(STATE["product_ids"]))
    _, indices = STATE["index"].search(query_vec, fetch_k)
    results = []
    for i in indices[0]:
        if i <= 0 or i >= len(STATE["product_ids"]):
            continue
        pid = STATE["product_ids"][i]
        if pid in exclude_ids or pid in results:
            continue
        results.append(pid)
        if len(results) >= k:
            break
    return results


@app.get("/health")
def health():
    return {"status": "ok", "model_version": STATE["version"]}


@app.get("/ready")
def ready():
    if not STATE["ready"]:
        raise HTTPException(status_code=503, detail="Model bundle not loaded")
    return {"ready": True, "catalog_size": len(STATE["product_ids"]) - 1}


@app.post("/recommend", response_model=RecommendResponse, dependencies=[Depends(verify_key)])
def recommend(req: RecommendRequest):
    t0 = time.perf_counter()
    k = min(req.top_k, 12)

    if req.mode == "trending":
        return RecommendResponse(
            product_ids=STATE["popular_ids"][:k],
            method="trending",
            model_version=STATE["version"],
            fallback=False,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    q_vec = build_query_vector(req.history_ids, req.favorite_ids)
    if q_vec is None:
        return RecommendResponse(
            product_ids=STATE["popular_ids"][:k],
            method="trending",
            model_version=STATE["version"],
            fallback=True,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
        )

    ids = retrieve_ids(q_vec, k=k)
    return RecommendResponse(
        product_ids=ids,
        method=req.mode,
        model_version=STATE["version"],
        fallback=False,
        latency_ms=round((time.perf_counter() - t0) * 1000, 2),
    )


@app.get("/similar/{product_id}", response_model=RecommendResponse, dependencies=[Depends(verify_key)])
def similar_items(product_id: str, top_k: int = 12):
    t0 = time.perf_counter()
    if product_id not in STATE["id_to_idx"]:
        raise HTTPException(status_code=404, detail="Product ID not found in catalog")

    idx = STATE["id_to_idx"][product_id]
    q_vec = STATE["item_embeddings"][idx : idx + 1].copy()
    ids = retrieve_ids(q_vec, k=min(top_k, 12), exclude_ids={product_id})
    return RecommendResponse(
        product_ids=ids,
        method="similar_items",
        model_version=STATE["version"],
        fallback=False,
        latency_ms=round((time.perf_counter() - t0) * 1000, 2),
    )


@app.post("/compare", dependencies=[Depends(verify_key)])
def compare(req: RecommendRequest):
    k = min(req.top_k, 12)
    t0 = time.perf_counter()
    trending = STATE["popular_ids"][:k]
    t_trend = round((time.perf_counter() - t0) * 1000, 2)

    t1 = time.perf_counter()
    q_vec = build_query_vector(req.history_ids, req.favorite_ids)
    if q_vec is None:
        retrieval = trending
        fallback = True
    else:
        retrieval = retrieve_ids(q_vec, k=k)
        fallback = False
    t_ret = round((time.perf_counter() - t1) * 1000, 2)

    return {
        "model_version": STATE["version"],
        "fallback": fallback,
        "trending": {"product_ids": trending, "latency_ms": t_trend},
        "retrieval": {"product_ids": retrieval, "latency_ms": t_ret},
        "reranked": {"product_ids": retrieval, "latency_ms": t_ret},
    }