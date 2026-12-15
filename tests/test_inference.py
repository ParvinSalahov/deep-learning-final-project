import numpy as np
import pytest
import torch

from inference import ShopperRequest, UnifiedRecommender
from item_tower import IdItemTower, build_item_tower
from model_loading import checkpoint_sha256, load_retrieval_models
from preference_encoder import PreferenceEncoder
from prepare_data import METADATA, Purchases, to_day
from retrieval import FaissRetriever
from shopper_tower import ShopperTower
from train_preference_encoder import main as train_preference_encoder


@pytest.fixture
def recommender():
    embed_dim = 16
    embeddings = np.zeros((6, embed_dim), dtype=np.float32)
    embeddings[1:] = np.eye(5, embed_dim, dtype=np.float32)
    item_tower = torch.nn.Embedding.from_pretrained(
        torch.from_numpy(embeddings), freeze=True, padding_idx=0
    )
    with torch.no_grad():
        item_tower.weight[0].zero_()

    product_field = list(METADATA).index("product_type_no")
    features = np.zeros((6, len(METADATA) + 1), dtype=np.int16)
    features[1:3, product_field] = 1
    features[3:5, product_field] = 2
    vocabularies = {
        field: ["<pad>", "tops", "bottoms"] for field in METADATA
    }
    purchases = Purchases(
        day=np.array([
            to_day("2020-09-10"), to_day("2020-09-10"),
            to_day("2020-09-11"), to_day("2020-09-11"),
            to_day("2020-09-12"),
        ]),
        customer=np.zeros(5, dtype=np.int32),
        item=np.array([1, 2, 1, 3, 5], dtype=np.int32),
    )
    retriever = FaissRetriever(embed_dim=embed_dim)
    retriever.build(embeddings)
    field_sizes = (features[:, :len(METADATA)].max(axis=0) + 1).tolist()
    preference_encoder = PreferenceEncoder(field_sizes, embed_dim=embed_dim, field_dim=4, hidden_dim=12)

    return UnifiedRecommender(
        item_tower=item_tower,
        shopper_tower=ShopperTower(embed_dim=embed_dim, hidden_dim=12),
        preference_encoder=preference_encoder,
        retriever=retriever,
        reranker=None,
        article_to_idx={str(1000 + i): i for i in range(1, 6)},
        idx_to_article=np.array([0, 1001, 1002, 1003, 1004, 1005]),
        item_features=features,
        feature_vocabularies=vocabularies,
        purchases=purchases,
        cutoff=to_day("2020-09-12"),
        item_embeddings=embeddings,
        max_seq_len=4,
        top_k=5,
        device=torch.device("cpu"),
    )


def test_pure_cold_request_returns_pre_cutoff_trending_article_ids(recommender):
    results = recommender.recommend(ShopperRequest())

    assert results == [1001, 1002, 1003]


@pytest.mark.parametrize(
    "shopper_request",
    [
        ShopperRequest(recent_purchases=[1001, 1002]),
        ShopperRequest(selected_styles={"product_type_no": "tops"}),
        ShopperRequest(favorites=[1003]),
        ShopperRequest(selected_styles={"product_type_no": "tops"}, favorites=[1003]),
    ],
)
def test_warm_and_preference_routes_return_catalog_ids(recommender, shopper_request):
    results = recommender.recommend(shopper_request)

    assert 1 <= len(results) <= 5
    assert set(results) <= {1001, 1002, 1003, 1004, 1005}
    assert len(results) == len(set(results))


def test_missing_preference_encoder_uses_category_and_favorite_adapters(recommender):
    recommender.preference_encoder = None

    style_results = recommender.recommend(
        ShopperRequest(selected_styles={"product_type_no": "tops"})
    )
    favorite_results = recommender.recommend(ShopperRequest(favorites=[1004]))

    assert style_results
    assert favorite_results


def test_unknown_article_and_invalid_status_are_reported(recommender):
    with pytest.raises(ValueError, match="Unknown catalog article ID"):
        recommender.recommend(ShopperRequest(favorites=[123456]))
    with pytest.raises(ValueError, match="status_idx"):
        recommender.recommend(ShopperRequest(recent_purchases=[1001], status_idx=4))


def test_retrieval_checkpoint_loader_restores_matching_towers(tmp_path):
    source_item_tower = IdItemTower(num_items=5, embed_dim=16)
    source_shopper_tower = ShopperTower(embed_dim=16, hidden_dim=12)
    config = {
        "model": {
            "embed_dim": 16,
            "hidden_dim": 12,
            "dropout": 0.1,
            "pooling": "attention",
        }
    }
    checkpoint_path = tmp_path / "two_tower_checkpoint.pt"
    torch.save(
        {
            "item_tower": source_item_tower.state_dict(),
            "shopper_tower": source_shopper_tower.state_dict(),
            "split": "test",
            "tower_kind": "id",
            "config": config,
        },
        checkpoint_path,
    )
    processed = tmp_path / "processed"
    processed.mkdir()
    np.save(processed / "item_features.npy", np.zeros((6, len(METADATA) + 1), dtype=np.int16))

    item_tower, shopper_tower, _ = load_retrieval_models(
        checkpoint_path,
        processed,
        torch.device("cpu"),
        expected_split="test",
        expected_tower_kind="id",
    )

    torch.testing.assert_close(item_tower.embed.weight, source_item_tower.embed.weight)
    source_item_tower.eval()
    source_shopper_tower.eval()
    query = torch.ones(1, 4, dtype=torch.long)
    torch.testing.assert_close(
        shopper_tower(item_tower(query), torch.ones(1, 4, dtype=torch.bool), torch.zeros(1),
                      torch.zeros(1, dtype=torch.long)),
        source_shopper_tower(source_item_tower(query), torch.ones(1, 4, dtype=torch.bool),
                             torch.zeros(1), torch.zeros(1, dtype=torch.long)),
    )
    with pytest.raises(ValueError, match="split"):
        load_retrieval_models(
            checkpoint_path, processed, torch.device("cpu"), expected_split="validation"
        )


def test_trained_preference_encoder_requires_its_original_tower(tiny, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    monkeypatch.setattr("inference.load_contract", lambda: tiny["contract"])
    monkeypatch.setattr("train_preference_encoder.load_contract", lambda: tiny["contract"])
    folder = tmp_path / "runs/retrieval/validation/hybrid"
    folder.mkdir(parents=True)
    tower_path = folder / "two_tower_checkpoint.pt"
    tower = build_item_tower("hybrid", tiny["processed"]).eval()
    options = dict(embed_dim=128, hidden_dim=128, dropout=0.1, pooling="attention")
    checkpoint = {
        "split": "validation", "tower_kind": "hybrid", "config": {"model": options},
        "item_tower": tower.state_dict(), "shopper_tower": ShopperTower(**options).state_dict(),
    }
    torch.save(checkpoint, tower_path)
    with torch.no_grad():
        vectors = tower(torch.arange(len(tiny["article_ids"]) + 1)).numpy()
    np.save(folder / "item_embeddings.npy", vectors)
    index = FaissRetriever()
    index.build(vectors)
    index.save(folder / "faiss_exact.index")

    monkeypatch.setattr("sys.argv", ["train_preference_encoder.py", "--split", "validation", "--epochs", "1"])
    train_preference_encoder()
    model = UnifiedRecommender.from_artifacts(split="validation")
    assert not model.preference_encoder.training
    assert model.preference_metadata["retrieval_sha256"] == checkpoint_sha256(tower_path)
    request = ShopperRequest(favorites=[int(tiny["article_ids"][0])])
    assert model.recommend_with_details(request)["route"] == "preference_encoder"

    # A replacement run can have the same split, architecture, and filename.
    checkpoint["item_tower"] = build_item_tower("hybrid", tiny["processed"]).state_dict()
    torch.save(checkpoint, tower_path)
    with pytest.raises(ValueError, match="different retrieval checkpoint"):
        UnifiedRecommender.from_artifacts(split="validation")
