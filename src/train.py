import json
import time
import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

from shopper_tower import ShopperTower
from retrieval import FaissRetriever
from evaluate import compute_recall_at_k


class ShopperInteractionDataset(Dataset):
    """Pairs each shopper's purchase history with one positive target item."""

    def __init__(self, npz_path: Path, targets_path: Path):
        data = np.load(npz_path, allow_pickle=True)
        self.seq_matrix = data["seq_matrix"]
        self.age_norm = data["age_norm"]
        self.status_idx = data["status_idx"]

        with open(targets_path, "r", encoding="utf-8") as f:
            targets_dict = json.load(f)

        self.samples = []
        for u_idx_str, pos_items in targets_dict.items():
            u_idx = int(u_idx_str)
            for item_idx in pos_items:
                self.samples.append((u_idx, int(item_idx)))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        u_idx, pos_item = self.samples[idx]
        return (
            torch.tensor(self.seq_matrix[u_idx], dtype=torch.long),
            torch.tensor(self.age_norm[u_idx], dtype=torch.float32),
            torch.tensor(self.status_idx[u_idx], dtype=torch.long),
            torch.tensor(pos_item, dtype=torch.long),
        )


class ItemEmbeddingTower(nn.Module):
    """
    Standalone learnable item embedding table (128-dim L2-normalized).
    Acts as a drop-in interface until Davud's metadata-based ItemTower is plugged in.
    """

    def __init__(self, num_items: int, embed_dim: int = 128):
        super().__init__()
        self.emb = nn.Embedding(num_items + 1, embed_dim, padding_idx=0)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.05)
        with torch.no_grad():
            self.emb.weight[0].zero_()

    def forward(self, item_indices: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.emb(item_indices), p=2, dim=-1)


def encode_all_shoppers(
    shopper_tower: ShopperTower,
    item_tower: nn.Module,
    seq_matrix: np.ndarray,
    age_norm: np.ndarray,
    status_idx: np.ndarray,
    device: torch.device,
    batch_size: int = 1024,
) -> np.ndarray:
    shopper_tower.eval()
    item_tower.eval()
    n_users = seq_matrix.shape[0]
    all_embs = []

    with torch.no_grad():
        for start in range(0, n_users, batch_size):
            end = min(start + batch_size, n_users)
            seq_b = torch.tensor(seq_matrix[start:end], dtype=torch.long, device=device)
            age_b = torch.tensor(age_norm[start:end], dtype=torch.float32, device=device)
            stat_b = torch.tensor(status_idx[start:end], dtype=torch.long, device=device)

            mask_b = seq_b != 0
            seq_emb_b = item_tower(seq_b)
            s_emb = shopper_tower(seq_emb_b, mask_b, age_b, stat_b)
            all_embs.append(s_emb.cpu().numpy())

    return np.vstack(all_embs).astype(np.float32)


def main():
    with open("configs/shopper_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    p_dir = Path(cfg["data"]["processed_dir"])
    out_dir = Path("runs/artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(p_dir / "article_mapping.json", "r", encoding="utf-8") as f:
        num_items = json.load(f)["num_items"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_ds = ShopperInteractionDataset(p_dir / "train_data.npz", p_dir / "train_targets.json")
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    print(f"Loaded {len(train_ds):,} positive (shopper, item) training pairs.")

    embed_dim = cfg["model"]["embed_dim"]
    item_tower = ItemEmbeddingTower(num_items=num_items, embed_dim=embed_dim).to(device)
    shopper_tower = ShopperTower(
        embed_dim=embed_dim,
        hidden_dim=cfg["model"]["hidden_dim"],
        dropout=cfg["model"]["dropout"],
        pooling=cfg["model"]["pooling"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        list(shopper_tower.parameters()) + list(item_tower.parameters()),
        lr=cfg["training"]["lr"],
        weight_decay=1e-4,
    )
    temperature = cfg["training"]["temperature"]

    # Training loop with in-batch negatives InfoNCE loss
    for epoch in range(1, cfg["training"]["epochs"] + 1):
        shopper_tower.train()
        item_tower.train()
        total_loss = 0.0
        t0 = time.perf_counter()

        for seq_b, age_b, stat_b, pos_item_b in train_loader:
            seq_b = seq_b.to(device, non_blocking=True)
            age_b = age_b.to(device, non_blocking=True)
            stat_b = stat_b.to(device, non_blocking=True)
            pos_item_b = pos_item_b.to(device, non_blocking=True)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                mask_b = seq_b != 0
                seq_emb_b = item_tower(seq_b)
                shopper_emb = shopper_tower(seq_emb_b, mask_b, age_b, stat_b)
                pos_item_emb = item_tower(pos_item_b)

                logits = (shopper_emb @ pos_item_emb.T) / temperature
                labels = torch.arange(logits.size(0), device=device)
                loss = F.cross_entropy(logits, labels)

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        elapsed = time.perf_counter() - t0
        print(f"Epoch {epoch}/{cfg['training']['epochs']} | Loss: {avg_loss:.4f} | Time: {elapsed:.1f}s")

    # Save trained weights
    torch.save(
        {
            "shopper_tower": shopper_tower.state_dict(),
            "item_tower": item_tower.state_dict(),
            "config": cfg,
        },
        out_dir / "two_tower_checkpoint.pt",
    )
    print("Saved model checkpoint to runs/artifacts/two_tower_checkpoint.pt")

    # Export all catalog item embeddings
    with torch.no_grad():
        all_item_ids = torch.arange(num_items + 1, dtype=torch.long, device=device)
        item_embeddings = item_tower(all_item_ids).cpu().numpy().astype(np.float32)
    np.save(out_dir / "item_embeddings.npy", item_embeddings)

    # Encode test shoppers and evaluate retrieval
    test_data = np.load(p_dir / "test_data.npz", allow_pickle=True)
    with open(p_dir / "test_targets.json", "r", encoding="utf-8") as f:
        test_targets = json.load(f)

    test_shopper_embs = encode_all_shoppers(
        shopper_tower,
        item_tower,
        test_data["seq_matrix"],
        test_data["age_norm"],
        test_data["status_idx"],
        device,
    )

    top_k = cfg["retrieval"]["top_k"]

    # 1. Exact Search (IndexFlatIP)
    exact_retriever = FaissRetriever(embed_dim=embed_dim, index_type="flat")
    exact_retriever.build(item_embeddings)
    exact_retriever.save(out_dir / "faiss_exact.index")
    exact_scores, exact_indices, t_exact = exact_retriever.search(test_shopper_embs, top_k=top_k)

    # 2. Approximate Search (IndexIVFFlat)
    approx_retriever = FaissRetriever(
        embed_dim=embed_dim,
        index_type="ivf",
        nlist=cfg["retrieval"]["nlist"],
        nprobe=cfg["retrieval"]["nprobe"],
    )
    approx_retriever.build(item_embeddings)
    approx_retriever.save(out_dir / "faiss_ivf.index")
    approx_scores, approx_indices, t_approx = approx_retriever.search(test_shopper_embs, top_k=top_k)

    # Save top-200 candidates for Teymur (Stage 2 Neural Reranker)
    np.savez_compressed(
        out_dir / "test_top200_candidates.npz",
        customer_ids=test_data["customer_ids"],
        candidate_indices=exact_indices,
        retrieval_scores=exact_scores,
    )

    # Evaluation metrics
    seq_lengths = test_data["seq_lengths"]
    overall_res = compute_recall_at_k(exact_indices, test_targets, k=top_k)
    warm_targets = {str(i): test_targets[str(i)] for i in range(len(seq_lengths)) if seq_lengths[i] > 0}
    warm_res = compute_recall_at_k(exact_indices, warm_targets, k=top_k)

    overlaps = [
        len(set(exact_indices[i]) & set(approx_indices[i])) / float(top_k)
        for i in range(len(test_shopper_embs))
    ]

    print("\n" + "=" * 65)
    print(f"TWO-TOWER RETRIEVAL RESULTS (Top-{top_k})")
    print("=" * 65)
    print(f"Overall Recall@{top_k}:          {overall_res[f'recall@{top_k}']:.4f}")
    print(f"Warm Shoppers Recall@{top_k}:    {warm_res[f'recall@{top_k}']:.4f} (Baseline: 0.1817)")
    print(f"Exact Search Time ({len(test_shopper_embs):,} users): {t_exact:.3f} s")
    print(f"IVF Search Time   ({len(test_shopper_embs):,} users): {t_approx:.3f} s")
    print(f"Approx-vs-Exact Recall@{top_k}:  {np.mean(overlaps):.4f}")
    print("=" * 65)


if __name__ == "__main__":
    main()
