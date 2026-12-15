import numpy as np
import pytest
import torch

from evaluate_cold_start import (
    benchmark_latency,
    build_onboarding_requests,
    evaluate_onboarding,
    latency_summary,
    main,
)
from inference import ShopperRequest
from inference import UnifiedRecommender
from preference_encoder import PreferenceEncoder
from prepare_data import METADATA, Purchases, to_day
from retrieval import FaissRetriever
from shopper_tower import ShopperTower


@pytest.fixture
def recommender():
    embed_dim = 16
    embeddings = np.zeros((6, embed_dim), dtype=np.float32)
    embeddings[1:] = np.eye(5, embed_dim, dtype=np.float32)
    item_tower = torch.nn.Embedding.from_pretrained(
        torch.from_numpy(embeddings), freeze=True, padding_idx=0
    )
    product_field = list(METADATA).index("product_type_no")
    color_field = list(METADATA).index("colour_group_code")
    features = np.zeros((6, len(METADATA) + 1), dtype=np.int16)
    features[1:3, product_field], features[1:3, color_field] = 1, 2
    features[3:5, product_field], features[3:5, color_field] = 2, 1
    vocabularies = {field: ["<pad>", "tops", "bottoms"] for field in METADATA}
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


def test_onboarding_preferences_come_only_from_pre_cutoff_history(recommender):
    features = recommender.item_features.copy()
    rows = {
        "seq_matrix": np.array([[0, 0, 1, 2], [0, 0, 0, 0]]),
        "target_row": np.array([0, 1]),
        "target_item": np.array([3, 4]),
    }

    requests, eligible = build_onboarding_requests(
        rows, recommender.idx_to_article, features, recommender.feature_vocabularies
    )

    assert eligible.tolist() == [True, False]
    assert requests[0].favorites == [1002, 1001]
    assert requests[0].recent_purchases == ()
    assert requests[0].selected_styles["product_type_no"] == "tops"
    assert requests[0].selected_styles["colour_group_code"] == "bottoms"
    assert requests[1] == ShopperRequest()


def test_evaluation_compares_encoder_trending_and_category_matching(recommender):
    rows = {
        "seq_matrix": np.array([[0, 0, 1, 2], [0, 0, 3, 4]]),
        "target_row": np.array([0, 1]),
        "target_item": np.array([3, 5]),
    }

    result = evaluate_onboarding(recommender, rows, recommender.idx_to_article)

    assert result["evaluated_shoppers"] == 2
    assert set(result["metrics"]) == {
        "preference_encoder", "trending", "category_matching"
    }
    for metric_set in result["metrics"].values():
        assert set(metric_set) == {"recall@5", "ndcg@12", "map@12"}
        assert all(0 <= score <= 1 for score in metric_set.values())


def test_evaluation_rejects_a_missing_preference_encoder(recommender):
    recommender.preference_encoder = None

    with pytest.raises(ValueError, match="requires a trained preference encoder"):
        evaluate_onboarding(recommender, {}, recommender.idx_to_article)


def test_cli_stops_before_writing_a_report_without_checkpoint(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["evaluate_cold_start.py", "--split", "validation"])
    monkeypatch.setattr("evaluate_cold_start.load_contract", lambda: {"processed_dir": "data"})

    with pytest.raises(SystemExit) as error:
        main()

    assert error.value.code == 2
    assert "Missing preference encoder checkpoint" in capsys.readouterr().err
    assert not (tmp_path / "report").exists()


def test_evaluation_rejects_trending_fallback_after_empty_search(recommender, monkeypatch):
    rows = {
        "seq_matrix": np.array([[0, 0, 1, 2]]),
        "target_row": np.array([0]),
        "target_item": np.array([3]),
    }
    monkeypatch.setattr(
        recommender.retriever, "search",
        lambda query, top_k: (np.zeros((1, top_k)), np.zeros((1, top_k))),
    )

    with pytest.raises(RuntimeError, match="trending_fallback"):
        evaluate_onboarding(recommender, rows, recommender.idx_to_article)


def test_latency_summary_reports_required_statistics():
    summary = latency_summary([1.0, 2.0, 3.0, 4.0])

    assert set(summary) == {"mean_ms", "p50_ms", "p95_ms", "p99_ms"}
    assert summary["mean_ms"] == 2.5


def test_latency_benchmark_reports_single_and_batch_stages(recommender):
    requests = {
        "warm": [ShopperRequest(recent_purchases=[1001, 1002])],
        "preferences": [
            ShopperRequest(selected_styles={"product_type_no": "tops"}, favorites=[1001])
        ],
        "pure_cold": [ShopperRequest()],
    }

    results = benchmark_latency(recommender, requests, iterations=2, batch_size=2)

    assert set(results) == set(requests)
    for route in results.values():
        assert set(route) == {"single_user", "batch"}
        for mode in route.values():
            assert mode["end_to_end_call_latency"]["mean_ms"] >= 0
            assert set(mode["stage_latency_per_request"]) == {
                "encoder_ms", "faiss_ms", "reranker_ms"
            }
