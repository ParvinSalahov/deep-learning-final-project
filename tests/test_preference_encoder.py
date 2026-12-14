import numpy as np
import pytest
import torch

from preference_encoder import PreferenceEncoder, contrastive_loss, encode_selected_styles
from prepare_data import METADATA, Purchases, to_day
from train_preference_encoder import build_onboarding_pairs, train_encoder


def test_encode_selected_styles_uses_processed_metadata_codes():
    fields = list(METADATA)
    vocabularies = {field: ["<pad>", "first", "second"] for field in fields}

    encoded = encode_selected_styles(
        {"product_type_no": "first", "colour_group_code": ["second"]},
        vocabularies,
        fields,
    )

    assert encoded.shape == (2, len(fields))
    assert encoded[0, fields.index("product_type_no")] == 1
    assert encoded[1, fields.index("colour_group_code")] == 2
    assert np.count_nonzero(encoded[0]) == np.count_nonzero(encoded[1]) == 1


@pytest.mark.parametrize("bad_selection", [{"unknown": "first"}, {"product_type_no": "<pad>"}])
def test_encode_selected_styles_rejects_unknown_fields_and_padding(bad_selection):
    fields = list(METADATA)
    vocabularies = {field: ["<pad>", "first"] for field in fields}

    with pytest.raises(ValueError):
        encode_selected_styles(bad_selection, vocabularies, fields)


def test_encoder_handles_style_favorite_and_combined_requests():
    model = PreferenceEncoder([4, 5, 6], embed_dim=8, field_dim=4, hidden_dim=12)
    styles = torch.tensor([[[1, 0, 0], [0, 2, 0]], [[0, 2, 0], [0, 0, 0]]])
    favorites = torch.randn(2, 3, 8)
    favorite_mask = torch.tensor([[True, True, False], [True, True, False]])

    style_only = model(styles, favorite_mask=torch.zeros(2, 3, dtype=torch.bool))
    favorite_only = model(favorite_embeddings=favorites, favorite_mask=favorite_mask)
    combined = model(styles, favorites, favorite_mask=favorite_mask)

    for vectors in (style_only, favorite_only, combined):
        assert vectors.shape == (2, 8)
        torch.testing.assert_close(vectors.norm(dim=-1), torch.ones(2))
    assert not torch.allclose(style_only[0], favorite_only[0])


def test_encoder_requires_at_least_one_modality_per_shopper():
    model = PreferenceEncoder([4, 5], embed_dim=8, field_dim=4, hidden_dim=12)
    styles = torch.zeros(2, 1, 2, dtype=torch.long)

    with pytest.raises(ValueError, match="Each shopper"):
        model(styles, favorite_mask=torch.zeros(2, 1, dtype=torch.bool))


def test_contrastive_loss_supports_repeated_positive_targets():
    shoppers = torch.nn.functional.normalize(torch.randn(4, 8), dim=-1)
    items = torch.nn.functional.normalize(torch.randn(4, 8), dim=-1)
    loss = contrastive_loss(shoppers, items, torch.tensor([1, 1, 2, 3]))

    assert torch.isfinite(loss)
    with pytest.raises(ValueError, match="temperature"):
        contrastive_loss(shoppers, items, torch.arange(4), temperature=0)


def test_onboarding_pairs_exclude_cutoff_and_future_purchases():
    cutoff = to_day("2020-09-10")
    purchases = Purchases(
        day=np.array([
            to_day("2020-09-07"), to_day("2020-09-08"),
            to_day("2020-09-10"), to_day("2020-09-11"),
        ]),
        customer=np.array([0, 0, 0, 0]),
        item=np.array([1, 2, 3, 4]),
    )
    features = np.zeros((5, len(METADATA)), dtype=np.int16)
    seeds, targets = build_onboarding_pairs(purchases, cutoff, features, max_favorites=2)

    assert seeds.tolist() == [[0, 1]]
    assert targets.tolist() == [2]


def test_training_only_updates_preference_encoder(tiny):
    features = np.load(tiny["processed"] / "item_features.npy")[:, :len(METADATA)]
    field_sizes = (features.max(axis=0) + 1).tolist()
    model = PreferenceEncoder(field_sizes, embed_dim=8, field_dim=4, hidden_dim=12)
    item_tower = torch.nn.Embedding(len(features), 8)
    with torch.no_grad():
        item_tower.weight.copy_(torch.nn.functional.normalize(item_tower.weight, dim=-1))
    original_item_weights = item_tower.weight.detach().clone()
    original_encoder_weights = model.field_embed.weight.detach().clone()
    seed_items = np.array([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=np.int32)
    target_items = np.array([3, 5, 7, 9], dtype=np.int32)

    train_encoder(
        item_tower, model, seed_items, target_items, features,
        epochs=1, batch_size=4, temperature=0.07, lr=0.01,
        seed=0, device=torch.device("cpu"),
    )

    torch.testing.assert_close(item_tower.weight, original_item_weights)
    assert not torch.equal(model.field_embed.weight, original_encoder_weights)
