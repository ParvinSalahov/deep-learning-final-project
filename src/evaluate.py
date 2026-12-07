import json
import numpy as np
from pathlib import Path


def compute_recall_at_k(predictions: np.ndarray, targets: dict, k: int = 200) -> dict:
    """
    Computes mean Recall@K across all shoppers in the evaluation split.

    Args:
        predictions: [num_users, K] array of predicted 1-based item indices.
        targets:     dict mapping str(user_idx) -> list of ground-truth 1-based item indices.
        k:           cutoff K (default 200).
    Returns:
        Dictionary with overall Recall@K and count of evaluated shoppers.
    """
    recalls = []
    num_users = predictions.shape[0]

    for u in range(num_users):
        gt_items = targets.get(str(u), [])
        if not gt_items:
            continue
        gt_set = set(gt_items)
        pred_set = set(predictions[u, :k].tolist())
        hits = len(gt_set & pred_set)
        recalls.append(hits / len(gt_set))

    return {
        f"recall@{k}": float(np.mean(recalls)) if recalls else 0.0,
        "num_shoppers": len(recalls),
    }


def evaluate_popularity_baseline(processed_dir: str = "data/processed", k: int = 200) -> None:
    p_dir = Path(processed_dir)
    top200_pop = np.load(p_dir / "popularity_top200.npy")
    test_data = np.load(p_dir / "test_data.npz", allow_pickle=True)
    with open(p_dir / "test_targets.json", "r", encoding="utf-8") as f:
        test_targets = json.load(f)

    seq_lengths = test_data["seq_lengths"]
    num_users = len(seq_lengths)

    # Every shopper gets the exact same top-200 popular items
    pop_preds = np.broadcast_to(top200_pop[:k], (num_users, k))

    overall = compute_recall_at_k(pop_preds, test_targets, k=k)

    # Breakdown: Warm shoppers (with history) vs Cold-start shoppers (0 history)
    warm_targets = {str(i): test_targets[str(i)] for i in range(num_users) if seq_lengths[i] > 0}
    cold_targets = {str(i): test_targets[str(i)] for i in range(num_users) if seq_lengths[i] == 0}

    warm_res = compute_recall_at_k(pop_preds, warm_targets, k=k)
    cold_res = compute_recall_at_k(pop_preds, cold_targets, k=k)

    print("=" * 60)
    print(f"POPULARITY BASELINE EVALUATION (Top-{k})")
    print("=" * 60)
    print(f"Overall Recall@{k}:    {overall[f'recall@{k}']:.4f} ({overall['num_shoppers']:,} shoppers)")
    print(f"Warm Shoppers (>0):    {warm_res[f'recall@{k}']:.4f} ({warm_res['num_shoppers']:,} shoppers)")
    print(f"Cold-Start (0 hist):   {cold_res[f'recall@{k}']:.4f} ({cold_res['num_shoppers']:,} shoppers)")
    print("=" * 60)


if __name__ == "__main__":
    evaluate_popularity_baseline()
