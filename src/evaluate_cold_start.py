"""Evaluate cold-start onboarding recommendations and inference latency.

Run from the repository root:
    python src/evaluate_cold_start.py --split validation
"""

import argparse
from collections.abc import Mapping, Sequence
import json
from pathlib import Path
from time import perf_counter

import numpy as np

if __package__:
    from .inference import ShopperRequest, UnifiedRecommender
    from .metrics import average, score_shoppers
    from .model_loading import checkpoint_sha256
    from .prepare_data import METADATA, load_contract
else:
    from inference import ShopperRequest, UnifiedRecommender
    from metrics import average, score_shoppers
    from model_loading import checkpoint_sha256
    from prepare_data import METADATA, load_contract


STYLE_FIELDS = ("product_type_no", "product_group_name", "colour_group_code")


def build_onboarding_requests(
    rows: Mapping[str, np.ndarray],
    idx_to_article: np.ndarray,
    item_features: np.ndarray,
    feature_vocabularies: Mapping[str, Sequence[str]],
    max_favorites: int = 5,
) -> tuple[list[ShopperRequest], np.ndarray]:
    """Derive simulated onboarding preferences from pre-cutoff histories only."""
    if max_favorites < 1:
        raise ValueError("max_favorites must be positive")
    history = rows["seq_matrix"]
    requests: list[ShopperRequest] = []
    eligible = np.zeros(len(history), dtype=bool)
    field_positions = {field: position for position, field in enumerate(METADATA)}

    for row_index, sequence in enumerate(history):
        seen: list[int] = []
        seen_set: set[int] = set()
        for item in sequence[::-1]:
            item_index = int(item)
            if item_index and item_index not in seen_set:
                seen_set.add(item_index)
                seen.append(item_index)
            if len(seen) == max_favorites:
                break
        if not seen:
            requests.append(ShopperRequest())
            continue

        styles: dict[str, str] = {}
        for field in STYLE_FIELDS:
            position = field_positions[field]
            code = int(item_features[seen[0], position])
            vocabulary = feature_vocabularies[field]
            if 0 < code < len(vocabulary):
                styles[field] = vocabulary[code]

        requests.append(
            ShopperRequest(
                selected_styles=styles or None,
                favorites=[int(idx_to_article[item]) for item in seen],
            )
        )
        eligible[row_index] = True

    if not eligible.any():
        raise ValueError("No evaluation shoppers have pre-cutoff history for simulated onboarding")
    return requests, eligible


def pad_rankings(rows: int, width: int, rankings: Mapping[int, np.ndarray]) -> np.ndarray:
    """Place per-row ranked indices into the fixed-width metric input format."""
    result = np.zeros((rows, width), dtype=np.int64)
    for row, items in rankings.items():
        unique_items = list(dict.fromkeys(int(item) for item in items if int(item) > 0))
        result[row, :min(width, len(unique_items))] = unique_items[:width]
    return result


def evaluate_onboarding(
    recommender: UnifiedRecommender,
    rows: Mapping[str, np.ndarray],
    idx_to_article: np.ndarray,
) -> dict:
    """Compare the preference pipeline, trending, and category matching on one cohort."""
    if recommender.preference_encoder is None:
        raise ValueError("Cold-start evaluation requires a trained preference encoder")
    requests, eligible = build_onboarding_requests(
        rows,
        idx_to_article,
        recommender.item_features,
        recommender.feature_vocabularies,
    )
    targets_row, targets_item = rows["target_row"], rows["target_item"]
    preference_candidates: dict[int, np.ndarray] = {}
    preference_ranked: dict[int, np.ndarray] = {}
    category_ranked: dict[int, np.ndarray] = {}
    category_cache = {}

    cohort = np.flatnonzero(eligible)
    for count, row_index in enumerate(cohort, 1):
        request = requests[row_index]
        details = recommender.recommend_with_details(request)
        if details["route"] != "preference_encoder":
            raise RuntimeError(f"Expected preference_encoder for row {row_index}, got {details['route']}")
        preference_candidates[int(row_index)] = details["candidate_indices"]
        preference_ranked[int(row_index)] = details["ranked_indices"]
        styles = request.selected_styles
        if styles:
            # The cutoff and catalog are fixed, so identical onboarding styles share a ranking.
            key = tuple(styles.items())
            if key not in category_cache:
                category_cache[key] = recommender._category_matches(styles)
            category_ranked[int(row_index)] = category_cache[key]
        if count % 10000 == 0:
            print(f"Evaluated {count:,}/{len(cohort):,} onboarding requests", flush=True)

    n_rows = len(rows["seq_matrix"])
    top_k = recommender.top_k
    encoder_candidates = pad_rankings(n_rows, top_k, preference_candidates)
    encoder_top12 = pad_rankings(n_rows, 12, preference_ranked)
    trending = np.broadcast_to(recommender.trending[:top_k], (n_rows, min(top_k, len(recommender.trending))))
    if trending.shape[1] < top_k:
        trending = np.pad(trending, ((0, 0), (0, top_k - trending.shape[1])))
    trending = trending.astype(np.int64)
    category = pad_rankings(n_rows, top_k, category_ranked)

    encoder_retrieval_scores = score_shoppers(encoder_candidates, targets_row, targets_item)
    encoder_ranking_scores = score_shoppers(encoder_top12, targets_row, targets_item)
    trending_scores = score_shoppers(trending, targets_row, targets_item)
    category_scores = score_shoppers(category, targets_row, targets_item)

    def selected_metrics(scores: dict[str, np.ndarray], names: Sequence[str]) -> dict[str, float]:
        values = average(scores, eligible)
        return {name: values[name] for name in names}

    return {
        "evaluated_shoppers": int(eligible.sum()),
        "eligible_mask": eligible,
        "metrics": {
            "preference_encoder": {
                **selected_metrics(encoder_retrieval_scores, (f"recall@{top_k}",)),
                **selected_metrics(encoder_ranking_scores, ("ndcg@12", "map@12")),
            },
            "trending": selected_metrics(
                trending_scores, (f"recall@{top_k}", "ndcg@12", "map@12")
            ),
            "category_matching": selected_metrics(
                category_scores, (f"recall@{top_k}", "ndcg@12", "map@12")
            ),
        },
    }


def latency_summary(samples: Sequence[float]) -> dict[str, float]:
    """Summarize elapsed millisecond samples with the requested percentiles."""
    if not samples:
        raise ValueError("latency samples cannot be empty")
    values = np.asarray(samples, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(values)),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
    }


def benchmark_latency(
    recommender: UnifiedRecommender,
    requests_by_route: Mapping[str, Sequence[ShopperRequest]],
    iterations: int = 100,
    batch_size: int = 16,
) -> dict:
    """Measure single and batched end-to-end inference and per-stage latencies."""
    if iterations < 1 or batch_size < 1:
        raise ValueError("iterations and batch_size must be positive")

    report: dict = {}
    for route, route_requests in requests_by_route.items():
        if not route_requests:
            continue
        report[route] = {}
        for mode, size in (("single_user", 1), ("batch", batch_size)):
            end_to_end: list[float] = []
            per_request: list[float] = []
            stages = {"encoder_ms": [], "faiss_ms": [], "reranker_ms": []}
            for iteration in range(iterations):
                batch = [
                    route_requests[(iteration * size + offset) % len(route_requests)]
                    for offset in range(size)
                ]
                started = perf_counter()
                _, stage_means = recommender.recommend_batch(batch)
                elapsed = (perf_counter() - started) * 1000
                end_to_end.append(elapsed)
                per_request.append(elapsed / size)
                for stage, value in stage_means.items():
                    stages[stage].append(value)

            report[route][mode] = {
                "batch_size": size,
                "end_to_end_call_latency": latency_summary(end_to_end),
                "per_request_latency": latency_summary(per_request),
                "stage_latency_per_request": {
                    stage: latency_summary(samples) for stage, samples in stages.items()
                },
            }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["rerank_train", "validation", "test"], default="validation")
    parser.add_argument("--tower", choices=["metadata", "hybrid"], default="hybrid")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.iterations < 1 or args.batch_size < 1:
        parser.error("--iterations and --batch-size must be positive")

    contract = load_contract()
    processed = Path(contract["processed_dir"])
    split_dir = processed / args.split
    checkpoint = Path("runs/preference_encoder") / args.split / "preference_encoder.pt"
    if not checkpoint.is_file():
        parser.error(
            f"Missing preference encoder checkpoint: {checkpoint}. "
            f"Run python src/train_preference_encoder.py --split {args.split} --tower {args.tower} first."
        )
    recommender = UnifiedRecommender.from_artifacts(
        split=args.split, tower_kind=args.tower, preference_path=checkpoint
    )
    if recommender.preference_encoder is None or recommender.preference_encoder.training:
        parser.error(f"Failed to load a trained preference encoder in evaluation mode from {checkpoint}")
    digest = checkpoint_sha256(checkpoint)
    print(f"Loaded preference encoder in evaluation mode from {checkpoint} (SHA-256 {digest})", flush=True)
    with np.load(split_dir / "test_data.npz") as data:
        rows = {key: data[key] for key in data.files}
    idx_to_article = np.load(processed / "idx_to_article.npy")

    evaluation = evaluate_onboarding(recommender, rows, idx_to_article)
    requests, eligible = build_onboarding_requests(
        rows, idx_to_article, recommender.item_features, recommender.feature_vocabularies
    )
    warm_requests = [
        ShopperRequest(
            recent_purchases=[
                int(idx_to_article[int(item)]) for item in row if int(item) > 0
            ]
        )
        for row in rows["seq_matrix"]
        if np.any(row)
    ]
    preference_requests = [request for request, use in zip(requests, eligible) if use]
    cold_requests = [ShopperRequest()]
    latency = benchmark_latency(
        recommender,
        {
            "warm_shopper": warm_requests,
            "preference_cold_start": preference_requests,
            "pure_cold_start": cold_requests,
        },
        iterations=args.iterations,
        batch_size=args.batch_size,
    )

    output = args.output or Path("report") / f"part4_cold_start_{args.split}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "split": args.split,
        "cutoff": contract["cutoffs"][args.split],
        "tower": args.tower,
        "onboarding": {
            "checkpoint": checkpoint.as_posix(),
            "checkpoint_sha256": digest,
            **recommender.preference_metadata,
            "ranking": "reranker" if recommender.reranker is not None else "retrieval_scores",
            "index": "faiss_exact",
            "preference_encoder_requests": evaluation["evaluated_shoppers"],
            "simulated_inputs": "favorites and selected styles are derived only from saved pre-cutoff histories",
            "evaluated_shoppers": evaluation["evaluated_shoppers"],
            "metrics": evaluation["metrics"],
        },
        "latency": {
            "iterations": args.iterations,
            "batch_size": args.batch_size,
            "routes": latency,
        },
    }
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
