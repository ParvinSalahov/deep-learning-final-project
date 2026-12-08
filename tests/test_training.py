"""Runs the whole training path on the miniature dataset."""
import numpy as np
import pytest
import yaml

import train_item_tower
from compare_item_towers import pick_withheld
from train_item_tower import load_rows, load_towers, recommend, save_towers, train_towers


@pytest.fixture
def settings(tiny):
    theirs = yaml.safe_load(open("configs/shopper_config.yaml", encoding="utf-8"))
    return {
        "contract": tiny["contract"],
        "num_items": len(tiny["article_ids"]),
        "shopper_tower": theirs["model"],
        "item_tower": {"field_dim": 8, "hidden_dim": 32},
        "training": {"batch_size": 64, "lr": 0.01, "temperature": 0.07, "epochs": {"id": 2, "metadata": 2, "hybrid": 2}},
    }


@pytest.mark.parametrize("kind", ["metadata", "id", "hybrid"])
def test_train_recommend_save_and_load(settings, kind, tmp_path, monkeypatch):
    (tmp_path / "fingerprints.json").write_text("{}")
    monkeypatch.setattr(train_item_tower, "FINGERPRINTS", tmp_path / "fingerprints.json")
    n = settings["num_items"]
    towers = train_towers(kind, load_rows(settings, "validation", "train"), settings, verbose=False)

    rows = load_rows(settings, "validation", "test")
    found = recommend(*towers, rows, n, k=50)
    assert found.shape == (len(rows["seq_lengths"]), 50)
    assert found.min() >= 1 and found.max() <= n, "padding must never be recommended"
    assert all(len(set(row)) == 50 for row in found.tolist())
    assert set(recommend(*towers, rows, n, k=5, only=np.arange(10, 30)).ravel()) <= set(range(10, 30))

    save_towers(tmp_path, kind, "validation", *towers, n)
    assert recommend(*load_towers(tmp_path, settings), rows, n, k=50).tolist() == found.tolist()

    (tmp_path / "fingerprints.json").write_text('{"test": "changed"}')
    with pytest.raises(ValueError, match="different version of the data"):
        load_towers(tmp_path, settings)


def test_withholding_hides_every_color_of_a_product(tiny):
    articles = np.load(tiny["processed"] / "idx_to_article.npy")
    hidden = pick_withheld(articles, share=0.25)
    assert len(hidden) == 0.25 * (len(articles) - 1)
    assert 0 not in hidden
    assert not set(articles[hidden] // 1000) & set(np.delete(articles, hidden) // 1000)
