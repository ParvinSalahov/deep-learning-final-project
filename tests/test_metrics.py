import numpy as np
import pytest

from evaluate import compute_recall_at_k
from metrics import average, score_shoppers


def test_hand_worked_example():
    recommended = np.array([[10, 11, 12, 13], [20, 21, 22, 23], [30, 31, 32, 33]])
    # Shopper 0 bought the 1st and 3rd suggestions plus one we missed. Shopper 1 bought nothing
    # we suggested. Shopper 2 bought nothing at all.
    scores = score_shoppers(recommended, np.array([0, 0, 0, 1]), np.array([10, 12, 99, 98]))

    assert scores["recall@4"][0] == pytest.approx(2 / 3)
    assert scores["map@12"][0] == pytest.approx((1 / 1 + 2 / 3) / 3)
    best = 1 / np.log2(2) + 1 / np.log2(3) + 1 / np.log2(4)
    assert scores["ndcg@12"][0] == pytest.approx((1 / np.log2(2) + 1 / np.log2(4)) / best)
    for values in scores.values():
        assert values[1] == 0
        assert np.isnan(values[2])
    assert average(scores)["recall@4"] == pytest.approx((2 / 3 + 0) / 2)


def test_recall_matches_parvins():
    rng = np.random.default_rng(0)
    recommended = np.array([rng.permutation(500)[:200] + 1 for _ in range(40)])
    targets = {str(u): (rng.permutation(500)[: rng.integers(1, 9)] + 1).tolist() for u in range(40)}
    row = np.array([int(u) for u, items in targets.items() for _ in items])
    item = np.array([i for items in targets.values() for i in items])
    ours = average(score_shoppers(recommended, row, item))["recall@200"]
    assert ours == pytest.approx(compute_recall_at_k(recommended, targets)["recall@200"])
