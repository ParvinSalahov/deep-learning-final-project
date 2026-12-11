import json
from pathlib import Path
import numpy as np
from prepare_data import load_contract, to_day


def load_labeled_candidates(split):
    data_dir = Path("data/processed") / split
    candidate_file = (
        Path("runs/retrieval") / split / "hybrid" / f"{split}_top200_candidates.npz"
    )

    with np.load(candidate_file) as candidates, np.load(data_dir / "test_data.npz") as data:
        assert np.array_equal(
            candidates["customer_ids"], data["customer_ids"]
        ), f"Shopper rows do not match for {split}"

        items = candidates["candidate_indices"]
        scores = candidates["retrieval_scores"]

    targets = json.loads((data_dir / "test_targets.json").read_text(encoding="utf-8"))
    mapping = json.loads((data_dir / "article_mapping.json").read_text(encoding="utf-8"))
    assert items.shape == scores.shape == (len(targets), 200)

    valid = (items > 0) & (items <= mapping["num_items"]) & np.isfinite(scores)
    labels = np.vstack([
        np.isin(row, targets[str(i)]) for i, row in enumerate(items)
    ]) & valid

    return items, scores, labels, valid


def build_reranker_features(split):
    items, scores, labels, valid = load_labeled_candidates(split)
    contract = load_contract()
    processed = Path(contract["processed_dir"])
    cutoff = to_day(contract["cutoffs"][split])

    metadata = json.loads((processed / "item_features.json").read_text(encoding="utf-8"))
    group_column = list(metadata).index("product_group_name")
    item_groups = np.load(processed / "item_features.npy")[:, group_column]

    # Count purchases from cutoff - 7 days up to, but excluding, cutoff.
    with np.load(processed / "purchases.npz") as purchases:
        start, end = np.searchsorted(purchases["day"], [cutoff - 7, cutoff])
        counts = np.bincount(purchases["item"][start:end], minlength=len(item_groups))
    log_popularity = np.log1p(counts.astype(np.float32))

    # The saved histories already contain only pre-cutoff purchases.
    with np.load(processed / split / "test_data.npz") as data:
        history = data["seq_matrix"]

    history_groups = item_groups[history]
    group_counts = np.zeros(
        (len(history), len(metadata["product_group_name"])), dtype=np.int32
    )
    rows, cols = np.nonzero(history_groups)
    np.add.at(group_counts, (rows, history_groups[rows, cols]), 1)
    history_lengths = np.maximum((history != 0).sum(axis=1), 1)

    safe_items = np.where(valid, items, 0)
    features = np.empty((*items.shape, 3), dtype=np.float32)
    features[:, :, 0] = scores
    features[:, :, 1] = log_popularity[safe_items]
    np.divide(
        group_counts[np.arange(len(items))[:, None], item_groups[safe_items]],
        history_lengths[:, None],
        out=features[:, :, 2],
    )
    features[~valid] = 0
    return features, labels, valid


if __name__ == "__main__":
    features, labels, valid = build_reranker_features("rerank_train")
    print("Feature shape:", features.shape)
    print(f"Positive labels: {labels.sum():,} / {valid.sum():,}")