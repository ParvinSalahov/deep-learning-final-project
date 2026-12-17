"""Serve the same PyTorch + HNSW pipeline as the offline experiments."""
from contextlib import asynccontextmanager
import hashlib
import json
import os
from pathlib import Path
import secrets
from time import perf_counter
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field

from src.inference import ShopperRequest, UnifiedRecommender


def load_bundle(root: Path):
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["version"] != "synthetic-v2":
        raise ValueError("Re-export the synthetic model")
    for name, digest in manifest["sha256"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Corrupt model input: {name}")
    model = UnifiedRecommender.from_artifacts(artifact_root=root, **manifest["settings"])
    if model.reranker is None or model.preference_encoder is None:
        raise ValueError("Both learned models are required")
    return model, manifest["version"]


@asynccontextmanager
async def lifespan(app):
    if not os.getenv("INFERENCE_API_KEY"):
        raise RuntimeError("Set INFERENCE_API_KEY")
    root = Path(os.getenv("MODEL_BUNDLE_DIR", "bundle/synthetic-v2"))
    app.state.model, app.state.version = load_bundle(root)
    yield


app = FastAPI(title="Fashion recommendations", lifespan=lifespan)


def authorize(x_api_key: str = Header(default="")):
    key = os.getenv("INFERENCE_API_KEY")
    if not key or not secrets.compare_digest(key.encode(), x_api_key.encode()):
        raise HTTPException(401, "Invalid API key")


class Profile(BaseModel):
    history_ids: list[str] = Field(default_factory=list, max_length=50)
    favorite_ids: list[str] = Field(default_factory=list, max_length=50)
    styles: list[str] = Field(default_factory=list, max_length=20)
    colors: list[str] = Field(default_factory=list, max_length=20)
    top_k: int = Field(default=12, ge=1, le=12)
    mode: Literal["trending", "retrieval", "reranked"] = "reranked"


@app.get("/health")
def health():
    return {"status": "ok", "model_version": app.state.version}


@app.get("/ready")
def ready():
    return {"ready": True, "catalog_size": len(app.state.model.article_to_idx)}


def ids(indices, k):
    model = app.state.model
    return [str(model.idx_to_article[i]) for i in indices if i > 0][:k]


@app.post("/compare", dependencies=[Depends(authorize)])
def compare(req: Profile):
    model = app.state.model
    start = perf_counter()
    trending = ids(model.trending, req.top_k)
    trend_ms = (perf_counter() - start) * 1000
    styles = {"section_no": req.styles, "colour_group_code": req.colors}
    request = ShopperRequest(recent_purchases=req.history_ids, favorites=req.favorite_ids,
                             selected_styles={k: v for k, v in styles.items() if v})
    try:
        result = model.recommend_with_details(request)
    except ValueError as exc:
        raise HTTPException(422, "Invalid product or preference") from exc
    times = result["timings"]
    retrieval_ms = times["encoder_ms"] + times["faiss_ms"]
    return {
        "model_version": app.state.version,
        "fallback": result["route"].startswith("trending"),
        "route": result["route"],
        "candidate_count": len(result["candidate_indices"]),
        "trending": {"product_ids": trending, "latency_ms": trend_ms},
        "retrieval": {"product_ids": ids(result["candidate_indices"], req.top_k),
                      "latency_ms": retrieval_ms},
        "reranked": {"product_ids": ids(result["ranked_indices"], req.top_k),
                     "latency_ms": retrieval_ms + times["reranker_ms"]},
    }


@app.post("/recommend", dependencies=[Depends(authorize)])
def recommend(req: Profile):
    result = compare(req)
    fallback = req.mode != "trending" and result["fallback"]
    method = "trending" if fallback else req.mode
    return {**result[method], "method": method, "fallback": fallback,
            "model_version": app.state.version}


@app.get("/similar/{product_id}", dependencies=[Depends(authorize)])
def similar(product_id: str, top_k: int = Query(default=12, ge=1, le=12)):
    model = app.state.model
    i = model.article_to_idx.get(product_id)
    if not i:
        raise HTTPException(404, "Unknown product")
    _, neighbors, seconds = model.retriever.search(model.item_embeddings[[i]], top_k + 2)
    return {"product_ids": ids(neighbors[0][neighbors[0] != i], top_k),
            "method": "similar_items", "fallback": False,
            "latency_ms": seconds * 1000, "model_version": app.state.version}
