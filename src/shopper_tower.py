import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionPooling(nn.Module):
    """Learns attention weights over a shopper's recent purchase sequence."""

    def __init__(self, embed_dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.Tanh(),
            nn.Linear(embed_dim // 2, 1),
        )

    def forward(self, item_seq_emb: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # item_seq_emb: [B, L, D], mask: [B, L] (True for valid items, False for PAD)
        scores = self.attn(item_seq_emb).squeeze(-1)  # [B, L]
        scores = scores.masked_fill(~mask, float("-inf"))

        # Handle cold-start shoppers where all positions are PAD
        all_pad = ~mask.any(dim=1, keepdim=True)
        scores = torch.where(all_pad, torch.zeros_like(scores), scores)

        weights = torch.softmax(scores, dim=-1)  # [B, L]
        weights = torch.where(all_pad, torch.zeros_like(weights), weights)

        pooled = torch.bmm(weights.unsqueeze(1), item_seq_emb).squeeze(1)  # [B, D]
        return pooled


class ShopperTower(nn.Module):
    """
    Encodes a shopper's recent purchase history and profile features
    into a 128-dimensional L2-normalized embedding vector.
    """

    def __init__(
        self,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        pooling: str = "attention",
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.pooling_type = pooling

        if pooling == "attention":
            self.pool = AttentionPooling(embed_dim)
        elif pooling == "mean":
            self.pool = None
        else:
            raise ValueError(f"Unsupported pooling type: {pooling}")

        self.status_emb = nn.Embedding(num_embeddings=4, embedding_dim=8)
        self.cold_start_emb = nn.Parameter(torch.randn(1, embed_dim) * 0.02)

        in_features = embed_dim + 1 + 8
        self.mlp = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(
        self,
        item_seq_emb: torch.Tensor,
        seq_mask: torch.Tensor,
        age_norm: torch.Tensor,
        status_idx: torch.Tensor,
    ) -> torch.Tensor:
        if self.pooling_type == "attention":
            pooled = self.pool(item_seq_emb, seq_mask)
        else:
            mask_f = seq_mask.unsqueeze(-1).float()
            lengths = mask_f.sum(dim=1).clamp(min=1.0)
            pooled = (item_seq_emb * mask_f).sum(dim=1) / lengths

        has_history = seq_mask.any(dim=1, keepdim=True)
        pooled = torch.where(has_history, pooled, self.cold_start_emb.expand_as(pooled))

        stat_vec = self.status_emb(status_idx)
        age_vec = age_norm.unsqueeze(-1)

        combined = torch.cat([pooled, age_vec, stat_vec], dim=-1)
        out = self.mlp(combined)
        return F.normalize(out, p=2, dim=-1)


if __name__ == "__main__":
    model = ShopperTower(embed_dim=128, hidden_dim=128, pooling="attention")
    dummy_seq = torch.randn(4, 20, 128)
    dummy_mask = torch.ones(4, 20, dtype=torch.bool)
    dummy_mask[0, :15] = False
    dummy_mask[3, :] = False
    dummy_age = torch.tensor([0.2, -0.5, 1.1, 0.0])
    dummy_status = torch.tensor([1, 1, 2, 0])

    emb = model(dummy_seq, dummy_mask, dummy_age, dummy_status)
    print("ShopperTower test passed | Output shape:", emb.shape, "| Norms:", torch.norm(emb, dim=-1).detach().numpy())
