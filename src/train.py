import argparse
import json
import time
import yaml
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path

from item_tower import build_item_tower
from shopper_tower import ShopperTower
from retrieval import FaissRetriever
from evaluate import compute_recall_at_k


def encode_all_shoppers(
    shopper_tower: ShopperTower,
    item_tower: torch.nn.Module,
    seq_matrix: np.ndarray,
    age_norm: np.ndarray,
    status_idx: np.ndarray,
    device: torch.device,
    batch_size: int = 2048,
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

            seq_emb_b = item_tower(seq_b)
            s_emb = shopper_tower(seq_emb_b, seq_b != 0, age_b, stat_b)
            all_embs.append(s_emb.cpu().numpy())

    return np.vstack(all_embs).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="Train Two-Tower retrieval and evaluate FAISS indexes.")
    parser.add_argument("--split", choices=["rerank_train", "validation", "test"], default="test")
    parser.add_argument("--tower", choices=["id", "metadata", "hybrid"], default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    with open("configs/shopper_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    split = args.split
    tower_kind = args.tower or cfg["model"]["item_tower_kind"]
    root_processed = Path(cfg["data"]["processed_dir"])
    split_dir = root_processed / split
    out_dir = Path("runs/retrieval") / split / tower_kind
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(root_processed / "article_mapping.json", "r", encoding="utf-8") as f:
        num_items = json.load(f)["num_items"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Split: {split} | Item Tower: {tower_kind} | Device: {device}")

    # Load training interactions
    train_data = np.load(split_dir / "train_data.npz", allow_pickle=True)
    history = torch.as_tensor(train_data["seq_matrix"], device=device)
    age = torch.as_tensor(train_data["age_norm"], device=device)
    status = torch.as_tensor(train_data["status_idx"], device=device)
    pair_row = torch.as_tensor(train_data["target_row"], dtype=torch.long, device=device)
    pair_item = torch.as_tensor(train_data["target_item"], dtype=torch.long, device=device)
    print(f"Loaded {len(pair_row):,} training pairs.")

    embed_dim = cfg["model"]["embed_dim"]
    item_tower = build_item_tower(tower_kind, root_processed, embed_dim=embed_dim).to(device)
    shopper_tower = ShopperTower(
        embed_dim=embed_dim,
        hidden_dim=cfg["model"]["hidden_dim"],
        dropout=cfg["model"]["dropout"],
        pooling=cfg["model"]["pooling"],
    ).to(device)

    # Popularity bias correction (logQ adjustment)
    counts = torch.bincount(pair_item, minlength=num_items + 1).float()
    log_share = (counts / counts.sum()).clamp(min=1e-12).log()

    optimizer = torch.optim.AdamW(
        list(shopper_tower.parameters()) + list(item_tower.parameters()),
        lr=cfg["training"]["lr"],
        weight_decay=1e-4,
    )
    batch_size = cfg["training"]["batch_size"]
    epochs = cfg["training"]["epochs"]
    temperature = cfg["training"]["temperature"]

    for epoch in range(1, epochs + 1):
        shopper_tower.train()
        item_tower.train()
        total_loss = 0.0
        t0 = time.perf_counter()

        perm = torch.randperm(len(pair_row), device=device)
        for batch in perm.split(batch_size):
            row_b = pair_row[batch]
            item_b = pair_item[batch]
            seen_b = history[row_b].long()

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                shopper_emb = shopper_tower(item_tower(seen_b), seen_b != 0, age[row_b], status[row_b])
                pos_item_emb = item_tower(item_b)

                logits = (shopper_emb @ pos_item_emb.T) / temperature - log_share[item_b]

                # Mask out false negatives in the batch (same shopper or same item)
                false_neg = (item_b[:, None] == item_b) | (row_b[:, None] == row_b)
                false_neg.fill_diagonal_(False)
                logits = logits.masked_fill(false_neg, float("-inf"))

                loss = F.cross_entropy(logits, torch.arange(len(batch), device=device))

            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)

        print(f"Epoch {epoch}/{epochs} | Loss: {total_loss / len(pair_row):.4f} | Time: {time.perf_counter() - t0:.1f}s")

    # Save checkpoint
    torch.save(
        {
            "shopper_tower": shopper_tower.state_dict(),
            "item_tower": item_tower.state_dict(),
            "split": split,
            "tower_kind": tower_kind,
            "config": cfg,
        },
        out_dir / "two_tower_checkpoint.pt",
    )

    # Export item embeddings in eval mode
    item_tower.eval()
    with torch.no_grad():
        all_item_ids = torch.arange(num_items + 1, dtype=torch.long, device=device)
        item_embeddings = item_tower(all_item_ids).cpu().numpy().astype(np.float32)
    np.save(out_dir / "item_embeddings.npy", item_embeddings)

    # Encode evaluation shoppers
    test_data = np.load(split_dir / "test_data.npz", allow_pickle=True)
    with open(split_dir / "test_targets.json", "r", encoding="utf-8") as f:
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
    seq_lengths = test_data["seq_lengths"]
    warm_targets = {str(i): test_targets[str(i)] for i in range(len(seq_lengths)) if seq_lengths[i] > 0}
    cold_targets = {str(i): test_targets[str(i)] for i in range(len(seq_lengths)) if seq_lengths[i] == 0}

    # Benchmark Exact (FlatIP) vs Approximate (IVF & HNSW)
    exact_ret = FaissRetriever(embed_dim=embed_dim, index_type="flat")
    exact_ret.build(item_embeddings)
    exact_ret.save(out_dir / "faiss_exact.index")
    exact_scores, exact_idx, t_exact = exact_ret.search(test_shopper_embs, top_k=top_k)

    ivf_ret = FaissRetriever(
        embed_dim=embed_dim,
        index_type="ivf",
        nlist=cfg["retrieval"]["nlist"],
        nprobe=cfg["retrieval"]["nprobe"],
    )
    ivf_ret.build(item_embeddings)
    _, ivf_idx, t_ivf = ivf_ret.search(test_shopper_embs, top_k=top_k)

    hnsw_ret = FaissRetriever(
        embed_dim=embed_dim,
        index_type="hnsw",
        hnsw_m=cfg["retrieval"]["hnsw_m"],
        hnsw_ef_search=cfg["retrieval"]["hnsw_ef_search"],
    )
    hnsw_ret.build(item_embeddings)
    hnsw_ret.save(out_dir / "faiss_hnsw.index")
    _, hnsw_idx, t_hnsw = hnsw_ret.search(test_shopper_embs, top_k=top_k)

    # Also evaluate filtering out discontinued items (on_sale.npy)
    on_sale = np.load(split_dir / "on_sale.npy")
    on_sale_candidates = np.concatenate([[0], on_sale])
    onsale_ret = FaissRetriever(embed_dim=embed_dim, index_type="flat")
    onsale_ret.build(item_embeddings[on_sale_candidates])
    onsale_scores, onsale_local_idx, _ = onsale_ret.search(test_shopper_embs, top_k=top_k)
    onsale_idx = on_sale_candidates[onsale_local_idx]

    # Save top-200 candidates for Stage 2 Reranker (Teymur)
    np.savez_compressed(
        out_dir / f"{split}_top200_candidates.npz",
        customer_ids=test_data["customer_ids"],
        candidate_indices=exact_idx,
        retrieval_scores=exact_scores,
        onsale_candidate_indices=onsale_idx,
        onsale_retrieval_scores=onsale_scores,
    )

    overall_res = compute_recall_at_k(exact_idx, test_targets, k=top_k)
    warm_res = compute_recall_at_k(exact_idx, warm_targets, k=top_k)
    cold_res = compute_recall_at_k(exact_idx, cold_targets, k=top_k)
    onsale_res = compute_recall_at_k(onsale_idx, test_targets, k=top_k)
    ivf_res = compute_recall_at_k(ivf_idx, test_targets, k=top_k)
    hnsw_res = compute_recall_at_k(hnsw_idx, test_targets, k=top_k)

    ivf_overlap = float(np.mean([len(set(exact_idx[i]) & set(ivf_idx[i])) / top_k for i in range(len(exact_idx))]))
    hnsw_overlap = float(np.mean([len(set(exact_idx[i]) & set(hnsw_idx[i])) / top_k for i in range(len(exact_idx))]))

    summary = {
        "seed": args.seed,
        "split": split,
        "tower_kind": tower_kind,
        "num_shoppers": len(test_shopper_embs),
        "exact_flat_ip": {
            "overall_recall@200": overall_res[f"recall@{top_k}"],
            "warm_recall@200": warm_res[f"recall@{top_k}"],
            "cold_recall@200": cold_res[f"recall@{top_k}"],
            "onsale_only_recall@200": onsale_res[f"recall@{top_k}"],
            "search_time_sec": round(t_exact, 4),
        },
        "approx_ivf": {
            "overall_recall@200": ivf_res[f"recall@{top_k}"],
            "approx_vs_exact_overlap": round(ivf_overlap, 4),
            "search_time_sec": round(t_ivf, 4),
        },
        "approx_hnsw": {
            "overall_recall@200": hnsw_res[f"recall@{top_k}"],
            "approx_vs_exact_overlap": round(hnsw_overlap, 4),
            "search_time_sec": round(t_hnsw, 4),
        },
    }

    report_path = Path("report") / f"part2_retrieval_{split}_{tower_kind}.json"
    report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 70)
    print(f"PART 2 RETRIEVAL & FAISS BENCHMARK ({split} | {tower_kind} tower)")
    print("=" * 70)
    print(f"Exact FlatIP Overall Recall@200:      {summary['exact_flat_ip']['overall_recall@200']:.4f}")
    print(f"Exact FlatIP Warm Shoppers (>0):      {summary['exact_flat_ip']['warm_recall@200']:.4f}")
    print(f"Exact FlatIP Cold-Start (0 hist):     {summary['exact_flat_ip']['cold_recall@200']:.4f}")
    print(f"Exact FlatIP (Active/On-Sale Items):  {summary['exact_flat_ip']['onsale_only_recall@200']:.4f}")
    print("-" * 70)
    print(f"Exact FlatIP Search Time:             {t_exact:.3f} s")
    print(f"Approx IVF   Search Time:             {t_ivf:.3f} s | Recall@200: {summary['approx_ivf']['overall_recall@200']:.4f} | Overlap: {ivf_overlap:.4f}")
    print(f"Approx HNSW  Search Time:             {t_hnsw:.3f} s | Recall@200: {summary['approx_hnsw']['overall_recall@200']:.4f} | Overlap: {hnsw_overlap:.4f}")
    print("=" * 70)


if __name__ == "__main__":
    main()
