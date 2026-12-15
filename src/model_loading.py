"""Load the exact shopper and item towers used to export a retrieval index."""

import hashlib
from pathlib import Path

import torch

if __package__:
    from .item_tower import build_item_tower
    from .shopper_tower import ShopperTower
else:
    from item_tower import build_item_tower
    from shopper_tower import ShopperTower


def checkpoint_sha256(path: Path) -> str:
    """Identify a specific training run even if its split and tower are reused."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_retrieval_models(
    checkpoint_path: str | Path,
    processed_dir: str | Path,
    device: torch.device,
    expected_split: str | None = None,
    expected_tower_kind: str | None = None,
) -> tuple[torch.nn.Module, ShopperTower, dict]:
    """Reconstruct models from the checkpoint saved beside the matching FAISS index."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if expected_split is not None and checkpoint["split"] != expected_split:
        raise ValueError("Retrieval checkpoint and requested split do not match")
    if expected_tower_kind is not None and checkpoint["tower_kind"] != expected_tower_kind:
        raise ValueError("Retrieval checkpoint and requested item tower do not match")

    config = checkpoint["config"]
    model_config = config["model"]
    embed_dim = model_config["embed_dim"]
    item_tower = build_item_tower(checkpoint["tower_kind"], processed_dir, embed_dim=embed_dim)
    shopper_options = {
        key: model_config[key]
        for key in ("embed_dim", "hidden_dim", "dropout", "pooling")
    }
    shopper_tower = ShopperTower(**shopper_options)
    item_tower.load_state_dict(checkpoint["item_tower"])
    shopper_tower.load_state_dict(checkpoint["shopper_tower"])
    return item_tower.to(device).eval(), shopper_tower.to(device).eval(), checkpoint


__all__ = ["checkpoint_sha256", "load_retrieval_models"]
