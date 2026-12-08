"""Checks the data splits on a miniature H&M dataset, mainly that no future purchases leak in."""
import json

import numpy as np
import pytest

import data as parvins_data
from conftest import CUTOFFS
from prepare_data import Histories, Purchases, load_contract, to_day, training_examples


def expected_week(tiny, start: str) -> dict:
    """Works out the right answer for one week the slow, obvious way."""
    p, end = tiny["purchases"], str(np.datetime64(start) + np.timedelta64(7, "D"))
    expected = {}
    for customer, bought in p[(p["t_dat"] >= start) & (p["t_dat"] < end)].groupby("customer_id"):
        history = p[(p["customer_id"] == customer) & (p["t_dat"] < start)]["item"].tolist()[-20:]
        expected[customer] = ([0] * (20 - len(history)) + history, set(bought["item"]))
    return expected


def test_padding_is_zero_and_products_start_at_one(tiny):
    index_to_article = np.load(tiny["processed"] / "idx_to_article.npy")
    mapping = json.loads((tiny["processed"] / "article_mapping.json").read_text())
    assert index_to_article[0] == 0
    assert index_to_article[1:].tolist() == tiny["article_ids"].tolist()
    assert mapping["num_items"] == len(tiny["article_ids"])
    assert all(index_to_article[i] == int(a) for a, i in mapping["article_to_idx"].items())


@pytest.mark.parametrize("split", CUTOFFS)
def test_predicted_week_uses_only_earlier_purchases(tiny, split):
    expected = expected_week(tiny, CUTOFFS[split])
    rows = np.load(tiny["processed"] / split / "test_data.npz")
    assert rows["customer_ids"].tolist() == sorted(expected)
    for r, customer in enumerate(rows["customer_ids"]):
        history, bought = expected[customer]
        assert rows["seq_matrix"][r].tolist() == history
        assert set(rows["target_item"][rows["target_row"] == r]) == bought


@pytest.mark.parametrize("split", CUTOFFS)
def test_training_rows_are_the_weeks_before_the_cutoff(tiny, split):
    rows = np.load(tiny["processed"] / split / "train_data.npz")
    r = 0
    for weeks_back in (3, 2, 1):
        start = str(np.datetime64(CUTOFFS[split]) - np.timedelta64(7 * weeks_back, "D"))
        for customer, (history, bought) in sorted(expected_week(tiny, start).items()):
            assert rows["customer_ids"][r] == customer
            assert rows["seq_matrix"][r].tolist() == history
            assert set(rows["target_item"][rows["target_row"] == r]) == bought
            r += 1
    assert r == len(rows["customer_ids"])


def test_same_output_as_parvins_pipeline(tiny, tmp_path):
    """src/data.py and src/prepare_data.py must agree on the test week, so the parts fit together."""
    parvins_data.prepare_shopper_data({"data": {
        "raw_dir": tiny["raw"], "processed_dir": tmp_path, "max_seq_len": 20,
        "train_target_start": "2020-09-09", "test_target_start": CUTOFFS["test"],
    }})
    ours, theirs = tiny["processed"] / "test", tmp_path
    a, b = np.load(ours / "test_data.npz"), np.load(theirs / "test_data.npz", allow_pickle=True)
    for key in ("customer_ids", "seq_matrix", "seq_lengths", "status_idx"):
        assert a[key].tolist() == b[key].tolist(), key
    np.testing.assert_allclose(a["age_norm"], b["age_norm"])
    assert (a["seq_lengths"] == 0).any(), "the test data should include new shoppers"

    load = lambda folder: {k: set(v) for k, v in json.loads((folder / "test_targets.json").read_text()).items()}
    assert load(ours) == load(theirs)
    assert json.loads((ours / "article_mapping.json").read_text()) == json.loads((theirs / "article_mapping.json").read_text())
    assert set(np.load(ours / "popularity_top200.npy")) == set(np.load(theirs / "popularity_top200.npy"))


@pytest.mark.parametrize("split", CUTOFFS)
def test_on_sale_list_drops_only_discontinued_items(tiny, split):
    p, cutoff = tiny["purchases"], CUTOFFS[split]
    recent = str(np.datetime64(cutoff) - np.timedelta64(28, "D"))
    sold_before = set(p[p["t_dat"] < cutoff]["item"])
    sold_recently = set(p[(p["t_dat"] >= recent) & (p["t_dat"] < cutoff)]["item"])
    expected = set(range(1, len(tiny["article_ids"]) + 1)) - (sold_before - sold_recently)
    assert set(np.load(tiny["processed"] / split / "on_sale.npy").tolist()) == expected
    assert sold_before - sold_recently, "the test data should include discontinued items"


def test_withheld_items_never_reach_training(tiny):
    purchases = Purchases.load(tiny["processed"] / "purchases.npz")
    hidden = np.array([3, 4, 17, 18])
    visible = purchases.without_items(hidden)
    rows = training_examples(visible, Histories(visible, len(tiny["customers"])), to_day(CUTOFFS["test"]), 3, 20)
    assert np.isin(hidden, purchases.item).all()
    assert not np.isin(rows["seq_matrix"], hidden).any()
    assert not np.isin(rows["target_item"], hidden).any()


def test_contract_agrees_with_parvins_config():
    contract, theirs = load_contract(), parvins_data.load_config()
    assert contract["embed_dim"] == theirs["model"]["embed_dim"]
    assert contract["max_seq_len"] == theirs["data"]["max_seq_len"]
    assert contract["cutoffs"]["test"] == theirs["data"]["test_target_start"]
