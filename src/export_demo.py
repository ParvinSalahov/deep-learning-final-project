"""Package only the synthetic inputs used by the serving model."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import yaml

FILES = [
    "data/processed/article_mapping.json",
    "data/processed/item_features.npy",
    "data/processed/item_features.json",
    "data/processed/item_text.npy",
    "data/processed/idx_to_article.npy",
    "data/processed/purchases.npz",
    "runs/retrieval/test/hybrid/faiss_hnsw.index",
    "runs/retrieval/test/hybrid/item_embeddings.npy",
    "runs/retrieval/test/hybrid/two_tower_checkpoint.pt",
    "runs/preference_encoder/test/preference_encoder.pt",
    "runs/reranker/reranker.pt",
    "configs/contract.yaml"
]


def export():
    demo = Path("demo")
    ids = np.load(demo / "data/processed/idx_to_article.npy")
    if len(ids) != 1736 or ids[1] != 1001001:
        raise ValueError("Unexpected catalog, expected the synthetic demo")
    root = Path("bundle/synthetic-v2")
    hashes = {}
    for name in FILES:
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(demo / name, dest)
        hashes[name] = hashlib.sha256(dest.read_bytes()).hexdigest()
    settings = yaml.safe_load(Path("configs/demo_inference.yaml").read_text())
    manifest = dict(version="synthetic-v2", settings=settings, sha256=hashes)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Exported {len(ids)-1} products to {root}")


if __name__ == "__main__":
    export()
