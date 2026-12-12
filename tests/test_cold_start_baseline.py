import numpy as np
import pytest

from cold_start_baseline import category_matching_items, trending_items
from prepare_data import METADATA, Purchases, to_day


def sample_data():
    # Item 0 is padding; item 1/2 share a category, item 3 has another category.
    item_features = np.zeros((4, len(METADATA) + 1), dtype=np.int16)
    product_type_position = list(METADATA).index("product_type_no")
    item_features[1:, product_type_position] = [1, 1, 2]
    purchases = Purchases(
        day=np.array([to_day("2020-09-10")] * 2 + [to_day("2020-09-11")] * 4
                     + [to_day("2020-09-12")], dtype=np.int16),
        customer=np.zeros(7, dtype=np.int32),
        item=np.array([1, 2, 1, 2, 2, 3, 3], dtype=np.int32),
    )
    vocabularies = {field: ["<pad>", "top", "trousers"] for field in METADATA}
    return purchases, item_features, vocabularies


def test_trending_excludes_cutoff_day():
    purchases, _, _ = sample_data()
    cutoff = to_day("2020-09-12")

    assert trending_items(purchases, cutoff, days=7, k=3).tolist() == [2, 1, 3]


def test_category_matching_filters_then_ranks_pre_cutoff_popularity():
    purchases, item_features, vocabularies = sample_data()
    cutoff = to_day("2020-09-12")

    result = category_matching_items(
        purchases,
        cutoff,
        item_features,
        vocabularies,
        {"product_type_no": "top"},
        days=7,
        k=10,
    )

    # Item 3 is most popular overall, but does not match; the cutoff-day purchase is excluded.
    assert result.tolist() == [2, 1]


@pytest.mark.parametrize(
    "styles, message",
    [
        ({}, "at least one"),
        ({"unknown": "top"}, "Unknown metadata field"),
        ({"product_type_no": "not-a-category"}, "not in the"),
    ],
)
def test_category_matching_rejects_invalid_preferences(styles, message):
    purchases, item_features, vocabularies = sample_data()

    with pytest.raises(ValueError, match=message):
        category_matching_items(
            purchases, to_day("2020-09-12"), item_features, vocabularies, styles
        )


@pytest.mark.parametrize("days,k", [(0, 5), (7, 0)])
def test_trending_requires_positive_window_and_limit(days, k):
    purchases, _, _ = sample_data()

    with pytest.raises(ValueError, match="positive"):
        trending_items(purchases, to_day("2020-09-12"), days=days, k=k)
