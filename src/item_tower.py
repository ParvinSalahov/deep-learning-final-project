"""Item towers: turn an item index into a 128-dimensional vector.

All towers share the interface src/train.py expects: item indices of any shape go in,
L2-normalized vectors come out, and the padding item (index 0) gets a zero vector.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MetadataItemTower(nn.Module):
    """Builds an item's vector from its category, color, garment type, age and description.

    It never sees which item it is looking at, only the item's metadata, so it can also
    place items that nobody has bought yet.
    """

    def __init__(
        self,
        item_codes: np.ndarray,  # [items + 1, fields], item_features.npy
        item_text: np.ndarray,   # [items + 1, text size], item_text.npy
        embed_dim: int = 128,
        field_dim: int = 32,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        codes = torch.as_tensor(np.asarray(item_codes), dtype=torch.long)
        sizes = codes.max(dim=0).values + 1
        first = torch.cumsum(sizes, dim=0) - sizes
        # All fields share one embedding table, each with its own block of rows.
        self.register_buffer("codes", codes + first)
        self.register_buffer("text", torch.as_tensor(np.asarray(item_text), dtype=torch.float32))
        self.embed = nn.Embedding(int(sizes.sum()), field_dim)
        self.mlp = nn.Sequential(
            nn.Linear(codes.shape[1] * field_dim + self.text.shape[1], hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
        )

    def encode(self, item: torch.Tensor) -> torch.Tensor:
        """Vectors for a list of items, before normalizing."""
        fields = self.embed(self.codes[item]).flatten(-2)
        return self.mlp(torch.cat([fields, self.text[item]], dim=-1))

    def forward(self, item: torch.Tensor) -> torch.Tensor:
        unique, position = item.unique(return_inverse=True)  # encode each item once, however often it appears
        vectors = F.normalize(self.encode(unique), dim=-1) * (unique != 0).unsqueeze(-1)
        return vectors[position]


class HybridItemTower(MetadataItemTower):
    """The metadata vector plus a learned correction for each item.

    Corrections start at zero, so an item nobody has bought keeps its pure metadata vector.
    In training, each item's correction is switched off half the time. Otherwise the tower
    leans on the corrections and places new items badly.
    """

    def __init__(self, item_codes: np.ndarray, item_text: np.ndarray, embed_dim: int = 128,
                 correction_dropout: float = 0.5, **kwargs):
        super().__init__(item_codes, item_text, embed_dim, **kwargs)
        self.correction_dropout = correction_dropout
        self.correction = nn.Embedding(len(item_codes), embed_dim, padding_idx=0)
        nn.init.zeros_(self.correction.weight)

    def encode(self, item: torch.Tensor) -> torch.Tensor:
        correction = self.correction(item)
        if self.training:
            correction = correction * (torch.rand(len(item), 1, device=item.device) >= self.correction_dropout)
        return super().encode(item) + correction


class IdItemTower(nn.Module):
    """One learned vector per item. The same model as the placeholder in src/train.py."""

    def __init__(self, num_items: int, embed_dim: int = 128):
        super().__init__()
        self.embed = nn.Embedding(num_items + 1, embed_dim, padding_idx=0)
        nn.init.normal_(self.embed.weight, std=0.05)
        with torch.no_grad():
            self.embed.weight[0].zero_()

    def forward(self, item: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.embed(item), dim=-1)


def build_item_tower(kind: str, processed_dir: str | Path = "data/processed", embed_dim: int = 128, **kwargs) -> nn.Module:
    """kind: "metadata", "id" or "hybrid". Extra arguments go to the metadata and hybrid towers."""
    processed = Path(processed_dir)
    codes = np.load(processed / "item_features.npy")
    if kind == "id":
        return IdItemTower(len(codes) - 1, embed_dim)
    tower = {"metadata": MetadataItemTower, "hybrid": HybridItemTower}[kind]
    return tower(codes, np.load(processed / "item_text.npy"), embed_dim, **kwargs)
