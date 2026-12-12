"""Encode selected item metadata and favorite-item vectors for cold-start shoppers."""

from collections.abc import Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def encode_selected_styles(
    selected_styles: Mapping[str, str | Sequence[str]],
    feature_vocabularies: Mapping[str, Sequence[str]],
    metadata_fields: Sequence[str],
) -> np.ndarray:
    """Convert readable metadata selections into rows of tower-compatible category codes."""
    positions = {field: index for index, field in enumerate(metadata_fields)}
    rows: list[np.ndarray] = []
    for field, selected in selected_styles.items():
        if field not in positions:
            raise ValueError(f"Unknown metadata field: {field}")
        values = [selected] if isinstance(selected, str) else list(selected)
        if not values:
            raise ValueError(f"No selected values provided for metadata field: {field}")
        vocabulary = feature_vocabularies.get(field)
        if vocabulary is None:
            raise ValueError(f"Missing vocabulary for metadata field: {field}")
        for value in values:
            try:
                code = vocabulary.index(value)
            except ValueError as exc:
                raise ValueError(f"Unknown value {value!r} for metadata field {field}") from exc
            if code == 0:
                raise ValueError("The padding value cannot be selected as a style")
            row = np.zeros(len(metadata_fields), dtype=np.int64)
            row[positions[field]] = code
            rows.append(row)
    if not rows:
        raise ValueError("At least one style preference is required")
    return np.stack(rows)


class PreferenceEncoder(nn.Module):
    """Fuse metadata-coded style choices and pooled frozen item embeddings."""

    def __init__(
        self,
        field_sizes: Sequence[int],
        embed_dim: int = 128,
        field_dim: int = 32,
        hidden_dim: int = 256,
    ):
        super().__init__()
        if not field_sizes or any(size < 1 for size in field_sizes):
            raise ValueError("field_sizes must contain positive vocabulary sizes")
        if min(embed_dim, field_dim, hidden_dim) < 1:
            raise ValueError("embedding and hidden dimensions must be positive")

        self.num_fields = len(field_sizes)
        self.embed_dim = embed_dim
        sizes = torch.as_tensor(field_sizes, dtype=torch.long)
        offsets = torch.cumsum(sizes, dim=0) - sizes
        self.register_buffer("field_sizes", sizes)
        self.register_buffer("field_offsets", offsets)
        self.field_embed = nn.Embedding(int(sizes.sum()), field_dim)
        self.style_projection = nn.Sequential(
            nn.Linear(self.num_fields * field_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.favorite_projection = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.style_modality = nn.Parameter(torch.empty(embed_dim))
        self.favorite_modality = nn.Parameter(torch.empty(embed_dim))
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim * 2 + 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        nn.init.normal_(self.style_modality, std=0.02)
        nn.init.normal_(self.favorite_modality, std=0.02)

    def forward(
        self,
        style_codes: torch.Tensor | None = None,
        favorite_embeddings: torch.Tensor | None = None,
        style_mask: torch.Tensor | None = None,
        favorite_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return normalized vectors; inputs are padded batches with explicit masks."""
        if style_codes is None and favorite_embeddings is None:
            raise ValueError("At least one of style_codes or favorite_embeddings is required")

        batch_sizes = [
            value.shape[0]
            for value in (style_codes, favorite_embeddings)
            if value is not None
        ]
        if len(set(batch_sizes)) != 1:
            raise ValueError("Style and favorite inputs must have the same batch size")
        batch_size = batch_sizes[0]
        device = self.field_offsets.device

        if style_codes is None:
            style_vector = torch.zeros(batch_size, self.embed_dim, device=device)
            has_styles = torch.zeros(batch_size, 1, device=device)
        else:
            if style_codes.ndim != 3 or style_codes.shape[2] != self.num_fields:
                raise ValueError("style_codes must have shape [batch, choices, metadata_fields]")
            codes = style_codes.to(device=device, dtype=torch.long)
            if codes.numel() and (
                (codes < 0) | (codes >= self.field_sizes.view(1, 1, -1))
            ).any():
                raise ValueError("style code out of range")
            if style_mask is None:
                valid_styles = codes.ne(0).any(dim=-1)
            else:
                if style_mask.shape != codes.shape[:2]:
                    raise ValueError("style_mask must have shape [batch, choices]")
                valid_styles = style_mask.to(device=device, dtype=torch.bool) & codes.ne(0).any(dim=-1)
            indices = codes + self.field_offsets.view(1, 1, -1)
            embedded = self.field_embed(indices).flatten(start_dim=-2)
            weighted = embedded * valid_styles.unsqueeze(-1)
            pooled = weighted.sum(dim=1) / valid_styles.sum(dim=1, keepdim=True).clamp(min=1)
            has_styles = valid_styles.any(dim=1, keepdim=True).to(dtype=pooled.dtype)
            style_vector = self.style_projection(pooled)
            style_vector = (style_vector + self.style_modality) * has_styles

        if favorite_embeddings is None:
            favorite_vector = torch.zeros(batch_size, self.embed_dim, device=device)
            has_favorites = torch.zeros(batch_size, 1, device=device)
        else:
            if favorite_embeddings.ndim != 3 or favorite_embeddings.shape[2] != self.embed_dim:
                raise ValueError("favorite_embeddings must have shape [batch, favorites, embed_dim]")
            favorites = favorite_embeddings.to(device=device, dtype=torch.float32)
            if favorite_mask is None:
                valid_favorites = favorites.norm(dim=-1) > 0
            else:
                if favorite_mask.shape != favorites.shape[:2]:
                    raise ValueError("favorite_mask must have shape [batch, favorites]")
                valid_favorites = favorite_mask.to(device=device, dtype=torch.bool)
            pooled = (favorites * valid_favorites.unsqueeze(-1)).sum(dim=1)
            pooled = pooled / valid_favorites.sum(dim=1, keepdim=True).clamp(min=1)
            has_favorites = valid_favorites.any(dim=1, keepdim=True).to(dtype=pooled.dtype)
            favorite_vector = self.favorite_projection(pooled)
            favorite_vector = (favorite_vector + self.favorite_modality) * has_favorites

        if not bool((has_styles.bool() | has_favorites.bool()).all()):
            raise ValueError("Each shopper must provide styles, favorites, or both")
        fused = self.fusion(torch.cat(
            [style_vector, favorite_vector, has_styles, has_favorites], dim=-1
        ))
        return F.normalize(fused, p=2, dim=-1)


def contrastive_loss(
    shopper_embeddings: torch.Tensor,
    target_embeddings: torch.Tensor,
    target_ids: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """Multi-positive InfoNCE that treats repeated target items as positives."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    logits = shopper_embeddings @ target_embeddings.T / temperature
    positive = target_ids[:, None].eq(target_ids[None, :])
    positive_logits = logits.masked_fill(~positive, float("-inf"))
    return (torch.logsumexp(logits, dim=1) - torch.logsumexp(positive_logits, dim=1)).mean()


__all__ = ["PreferenceEncoder", "contrastive_loss", "encode_selected_styles"]
