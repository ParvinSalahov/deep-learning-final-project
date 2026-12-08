"""Recommendation scores shared by all parts: Recall@200, NDCG@12 and MAP@12."""
import numpy as np


def score_shoppers(recommended: np.ndarray, target_row: np.ndarray, target_item: np.ndarray) -> dict[str, np.ndarray]:
    """Scores every shopper's ranked list against what they bought.

    Args:
        recommended: [shoppers, k] item indices, best first, no repeats within a row.
        target_row, target_item: one entry per item bought; target_row says which shopper (row).
    Returns:
        One value per shopper for each score. Shoppers with no targets get NaN.
    """
    shoppers, k = recommended.shape
    # Turn each (shopper, item) pair into a single number so pairs can be compared quickly.
    size = int(max(recommended.max(), target_item.max())) + 1
    bought = np.unique(target_row.astype(np.int64) * size + target_item)
    shown = np.arange(shoppers, dtype=np.int64)[:, None] * size + recommended
    hit = np.isin(shown, bought)

    n_bought = np.bincount(bought // size, minlength=shoppers)
    n = np.maximum(n_bought, 1)  # avoids dividing by zero; those shoppers become NaN below

    top = hit[:, :12]
    rank = np.arange(1, top.shape[1] + 1)
    discount = 1 / np.log2(rank + 1)
    best_dcg = np.cumsum(discount)[np.minimum(n, len(rank)) - 1]
    precision = np.cumsum(top, axis=1) / rank
    scores = {
        f"recall@{k}": hit.sum(axis=1) / n,
        "ndcg@12": (top * discount).sum(axis=1) / best_dcg,
        "map@12": (precision * top).sum(axis=1) / np.minimum(n, 12),
    }
    return {name: np.where(n_bought > 0, values, np.nan) for name, values in scores.items()}


def average(scores: dict[str, np.ndarray], who: np.ndarray | None = None) -> dict[str, float]:
    """Mean of each score, over all shoppers or only those where `who` is True."""
    return {name: float(np.nanmean(values if who is None else values[who])) for name, values in scores.items()}
