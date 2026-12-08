"""Checks that the item towers fit the slot in src/train.py and behave as described."""
import numpy as np
import pytest
import torch

from item_tower import MetadataItemTower, build_item_tower
from shopper_tower import ShopperTower

NUM_ITEMS = 50


@pytest.fixture
def folder(tmp_path):
    """Metadata for 50 items plus padding. Items 7 and 8 are identical; 9 and 10 differ from 7."""
    rng = np.random.default_rng(0)
    codes, text = rng.integers(1, 6, (NUM_ITEMS + 1, 4)), rng.normal(size=(NUM_ITEMS + 1, 8))
    codes[0], text[0] = 0, 0
    codes[8], text[8] = codes[7], text[7]
    codes[9], text[9] = codes[7] % 5 + 1, text[7]  # other categories, same description
    codes[10], text[10] = codes[7], -text[7]       # same categories, other description
    np.save(tmp_path / "item_features.npy", codes)
    np.save(tmp_path / "item_text.npy", text)
    return tmp_path


@pytest.mark.parametrize("kind", ["metadata", "id", "hybrid"])
@pytest.mark.parametrize("shape", [(6,), (6, 20)])
def test_any_shape_in_unit_vectors_out(folder, kind, shape):
    tower = build_item_tower(kind, folder).eval()
    items = torch.randint(0, NUM_ITEMS + 1, shape)
    items.view(-1)[0] = 0
    vectors = tower(items)
    assert vectors.shape == (*shape, 128)
    torch.testing.assert_close(vectors.norm(dim=-1), (items != 0).float())


@pytest.mark.parametrize("kind", ["metadata", "id", "hybrid"])
def test_trains_together_with_parvins_shopper_tower(folder, kind):
    item_tower, shopper_tower = build_item_tower(kind, folder), ShopperTower()
    history = torch.randint(0, NUM_ITEMS + 1, (8, 20))
    history[0] = 0  # a shopper with no purchases yet
    shopper = shopper_tower(item_tower(history), history != 0, torch.zeros(8), torch.zeros(8, dtype=torch.long))
    loss = torch.nn.functional.cross_entropy(shopper @ item_tower(torch.arange(1, 9)).T, torch.arange(8))
    loss.backward()
    assert loss.isfinite()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in item_tower.parameters())


def test_metadata_tower_sees_only_metadata(folder):
    vectors = build_item_tower("metadata", folder).eval()(torch.arange(NUM_ITEMS + 1))
    torch.testing.assert_close(vectors[7], vectors[8])
    assert not torch.allclose(vectors[7], vectors[9])
    assert not torch.allclose(vectors[7], vectors[10])


def test_hybrid_falls_back_to_metadata_for_unsold_items(folder):
    tower = build_item_tower("hybrid", folder).eval()
    with torch.no_grad():
        tower.correction.weight[7] = 1.0  # pretend item 7 was sold and item 8 never was
    vectors = tower(torch.tensor([7, 8]))
    metadata_only = torch.nn.functional.normalize(MetadataItemTower.encode(tower, torch.tensor([8])), dim=-1)
    torch.testing.assert_close(vectors[1:], metadata_only)
    assert not torch.allclose(vectors[0], vectors[1])
