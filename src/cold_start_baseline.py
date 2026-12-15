"""Pre-cutoff popularity and metadata-matched cold-start recommendations."""

from collections.abc import Mapping, Sequence

import numpy as np

if __package__:
    from .prepare_data import METADATA, Purchases, popular_items
else:
    from prepare_data import METADATA, Purchases, popular_items


def trending_items(
    purchases: Purchases,
    cutoff: int,
    days: int = 7,
    k: int = 200,
) -> np.ndarray:
    """Return recent best-sellers using purchases strictly before ``cutoff``."""
    if days < 1 or k < 1:
        raise ValueError("days and k must be positive")
    return popular_items(purchases, cutoff, days=days, k=k)


def category_matching_items(
    purchases: Purchases,
    cutoff: int,
    item_features: np.ndarray,
    feature_vocabularies: Mapping[str, Sequence[str]],
    selected_styles: Mapping[str, str | Sequence[str]],
    days: int = 7,
    k: int = 200,
) -> np.ndarray:
    """Rank pre-cutoff popular items matching every selected metadata field.

    ``selected_styles`` keys are the raw metadata column names from
    ``prepare_data.METADATA`` and values are readable labels from
    ``item_features.json``. Multiple values for a field are treated as alternatives.
    """
    if days < 1 or k < 1:
        raise ValueError("days and k must be positive")
    if item_features.ndim != 2 or item_features.shape[1] != len(METADATA) + 1:
        raise ValueError("item_features has an unexpected number of metadata fields")
    if len(item_features) < 1 or np.any(item_features[0] != 0):
        raise ValueError("item_features row 0 must be the all-zero padding item")
    if not selected_styles:
        raise ValueError("category matching requires at least one selected style")

    field_positions = {field: position for position, field in enumerate(METADATA)}
    matches = np.ones(len(item_features), dtype=bool)
    matches[0] = False

    for field, selected in selected_styles.items():
        if field not in field_positions:
            raise ValueError(f"Unknown metadata field: {field}")
        values = [selected] if isinstance(selected, str) else list(selected)
        if not values:
            raise ValueError(f"No selected values provided for metadata field: {field}")

        vocabulary = feature_vocabularies.get(field)
        if vocabulary is None:
            raise ValueError(f"Missing vocabulary for metadata field: {field}")
        codes = [index for index, label in enumerate(vocabulary) if label in values]
        if not codes:
            raise ValueError(f"Selected values are not in the {field} vocabulary")
        matches &= np.isin(item_features[:, field_positions[field]], codes)

    recent = purchases.window(cutoff - days, cutoff)
    counts = np.bincount(purchases.item[recent], minlength=len(item_features))
    matching_items = np.flatnonzero(matches & (counts > 0))
    order = np.argsort(-counts[matching_items], kind="stable")
    return matching_items[order[:k]].astype(np.int32)


__all__ = ["category_matching_items", "trending_items"]
