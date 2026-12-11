"""Load the trained neural reranker and rank candidates at inference time."""

import numpy as np
import torch
from torch import nn


class Reranker(nn.Module):
    def __init__(self, mean, scale):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))
        self.network = nn.Sequential(nn.Linear(3, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, features):
        return self.network((features - self.mean) / self.scale).squeeze(-1)


def load_reranker(checkpoint_path, device="cpu"):
    """Load the model and its saved feature normalization for inference."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = checkpoint["model_state"]
    model = Reranker(state["mean"], state["scale"])
    model.load_state_dict(state)
    return model.to(device).eval()


def top_items(items, scores, valid):
    order = np.argsort(-np.where(valid, scores, -np.inf), axis=1, kind="stable")[:, :12]
    ranked = np.take_along_axis(items, order, axis=1)
    return np.where(np.take_along_axis(valid, order, axis=1), ranked, 0)


@torch.inference_mode()
def rank_with_model(model, items, features, valid, device):
    """Rank prepared candidate matrices. Use item 0 to pad incomplete lists."""
    model.eval()
    ranked = []
    for start in range(0, len(items), 256):
        batch = slice(start, start + 256)
        scores = model(torch.from_numpy(features[batch]).to(device)).cpu().numpy()
        ranked.append(top_items(items[batch], scores, valid[batch]))
    return np.concatenate(ranked)


@torch.inference_mode()
def rerank_candidates(model, item_ids, retrieval_scores, purchase_counts_7d, category_affinity):
    """Return up to 12 unique positive IDs for one shopper, best first.

    Pass parallel one-dimensional inputs. Popularity is the raw trailing seven-day
    purchase count. Affinity is a share from 0 to 1. IDs may be internal indices
    or product IDs, provided all feature arrays use the same candidate order.
    """
    ids = np.asarray(item_ids, dtype=np.int64)
    scores = np.asarray(retrieval_scores, dtype=np.float32)
    counts = np.asarray(purchase_counts_7d, dtype=np.float32)
    affinity = np.asarray(category_affinity, dtype=np.float32)
    if ids.ndim != 1 or any(array.shape != ids.shape for array in (scores, counts, affinity)):
        raise ValueError("Expected one-dimensional candidate IDs and matching feature arrays")

    valid = (ids > 0) & np.isfinite(scores) & np.isfinite(counts) & np.isfinite(affinity)
    valid &= (counts >= 0) & (affinity >= 0) & (affinity <= 1)
    if not valid.any():
        return []

    ids = ids[valid]
    features = np.column_stack((scores[valid], np.log1p(counts[valid]), affinity[valid]))
    logits = model(torch.from_numpy(features).to(model.mean.device)).cpu().numpy()
    ranked = ids[np.argsort(-logits, kind="stable")].tolist()
    return list(dict.fromkeys(ranked))[:12]
