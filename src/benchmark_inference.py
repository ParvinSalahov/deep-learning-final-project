"""Compare serving indexes on validation data with python -m src.benchmark_inference."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import faiss
import numpy as np

from .evaluate_cold_start import build_onboarding_requests, latency_summary
from .inference import ShopperRequest, UnifiedRecommender
from .metrics import average, score_shoppers
from .prepare_data import load_contract


def smoke_test(model, history, preferences):
    """Exercise the public method and verify routes without exporting customer or item IDs."""
    cases = {
        "history": (history, "shopper_tower"),
        "styles": (ShopperRequest(selected_styles=preferences.selected_styles), "preference_encoder"),
        "favorites": (ShopperRequest(favorites=preferences.favorites), "preference_encoder"),
        "styles_and_favorites": (preferences, "preference_encoder"),
        "guest": (ShopperRequest(), "trending"),
    }
    result = {}
    for name, (request, expected) in cases.items():
        details = model.recommend_with_details(request)
        if details["route"] != expected:
            raise RuntimeError(f"{name} used {details['route']} instead of {expected}")
        ids = model.recommend(request)
        if not 1 <= len(ids) <= 12 or len(ids) != len(set(ids)):
            raise RuntimeError(f"{name} must return 1 to 12 distinct article IDs")
        if any(type(item) is not int or item <= 0 or str(item) not in model.article_to_idx for item in ids):
            raise RuntimeError(f"{name} returned an invalid catalog ID")
        result[name] = {"route": expected, "valid_unique_ids": len(ids)}
    return result


def compare_recall(models, requests, eligible, rows, route):
    """Encode once, then score both indexes against the same next-week purchases."""
    model = models["exact"]
    k = model.top_k
    recommendations = {name: np.zeros((len(eligible), k), dtype=np.int32) for name in models}
    cohort = np.flatnonzero(eligible)
    for start in range(0, len(cohort), 1024):
        batch = cohort[start:start + 1024]
        queries = []
        for i in batch:
            actual, query, _ = model._encode_request(requests[i])
            if actual != route or query is None or not np.isfinite(query).all():
                raise RuntimeError(f"Invalid {route} query for validation row {i}")
            queries.append(query)
        vectors = np.vstack(queries)
        for name, candidate in models.items():
            # FAISS normalizes the query array in place.
            scores, items, _ = candidate.retriever.search(vectors.copy(), top_k=k)
            valid = (items > 0) & (items < len(model.idx_to_article)) & np.isfinite(scores)
            if not valid.any(axis=1).all():
                raise RuntimeError(f"{name} returned no candidates for a {route} query")
            recommendations[name][batch] = np.where(valid, items, 0)
        if start % 16384 == 0:
            print(f"{route} compared {start + len(batch):,} of {len(cohort):,}", flush=True)

    recall = {}
    for name, items in recommendations.items():
        scores = score_shoppers(items, rows["target_row"], rows["target_item"])
        recall[name] = average(scores, eligible)[f"recall@{k}"]
    overlap = []
    for i in cohort:
        exact = set(recommendations["exact"][i]) - {0}
        overlap.append(len(exact.intersection(recommendations["hnsw"][i])) / len(exact))
    return {f"recall@{k}": recall, "fraction_of_exact_neighbors": float(np.mean(overlap))}


def compare_latency(models, requests, sample, route, warmup):
    """Alternate order on successive shoppers and time one warmed request at a time."""
    times = {name: {"faiss_ms": [], "inference_ms": []} for name in models}
    names = list(models)
    for i in range(warmup):
        for model in models.values():
            model.recommend(requests[sample[i % len(sample)]])
    for n, i in enumerate(sample):
        for name in names if n % 2 == 0 else names[::-1]:
            model = models[name]
            started = perf_counter()
            details = model.recommend_with_details(requests[i])
            ids = model._to_article_ids(details["ranked_indices"])
            elapsed = (perf_counter() - started) * 1000
            if details["route"] != route or not 1 <= len(ids) <= 12:
                raise RuntimeError(f"Unexpected {name} result on route {route}")
            times[name]["faiss_ms"].append(details["timings"]["faiss_ms"])
            times[name]["inference_ms"].append(elapsed)
    return {
        name: {stage: latency_summary(samples) for stage, samples in stages.items()}
        for name, stages in times.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=512, help="Timed requests per route and index")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hnsw-ef-search", type=int, default=128)
    parser.add_argument("--output", type=Path, default=Path("report/inference_validation.json"))
    args = parser.parse_args()
    if min(args.samples, args.warmup, args.hnsw_ef_search) < 1:
        parser.error("samples, warmup and hnsw-ef-search must be positive")
    contract = load_contract()
    models = {
        name: UnifiedRecommender.from_artifacts(
            split="validation", tower_kind="hybrid", index_type=name, hnsw_ef_search=args.hnsw_ef_search
        )
        for name in ("exact", "hnsw")
    }
    if any(m.preference_encoder is None or m.reranker is None for m in models.values()):
        raise RuntimeError("The comparison requires both the preference encoder and Part 3 reranker")
    model = models["exact"]
    with np.load(Path(contract["processed_dir"]) / "validation/test_data.npz") as archive:
        rows = {key: archive[key] for key in ("seq_matrix", "age_norm", "status_idx", "target_row", "target_item")}
    preferences, eligible = build_onboarding_requests(
        rows, model.idx_to_article, model.item_features, model.feature_vocabularies
    )
    histories = [
        ShopperRequest(
            recent_purchases=model.idx_to_article[sequence[sequence > 0]].tolist(),
            age_norm=float(rows["age_norm"][i]), status_idx=int(rows["status_idx"][i]),
        )
        for i, sequence in enumerate(rows["seq_matrix"])
    ]
    cohort = np.flatnonzero(eligible)
    sample = np.random.default_rng(args.seed).choice(cohort, min(args.samples, len(cohort)), replace=False)
    example = next(i for i in cohort if preferences[i].selected_styles)
    report = {
        "split": "validation", "cutoff": contract["cutoffs"]["validation"], "tower": "hybrid",
        "catalog_items": len(model.idx_to_article) - 1, "eligible_shoppers": len(cohort),
        "top_k": model.top_k, "hnsw_ef_search": models["hnsw"].retriever.index.hnsw.efSearch,
        "reranker": True, "faiss_version": faiss.__version__, "faiss_threads": faiss.omp_get_max_threads(),
        "torch_device": str(model.device), "faiss_device": "cpu",
        "timing": {"seed": args.seed, "warmups": args.warmup, "samples_per_route": len(sample), "concurrency": 1},
        "smoke_tests": {name: smoke_test(m, histories[example], preferences[example]) for name, m in models.items()},
        "routes": {},
    }
    for route, requests in (("shopper_tower", histories), ("preference_encoder", preferences)):
        result = compare_recall(models, requests, eligible, rows, route)
        result["latency"] = compare_latency(models, requests, sample, route, args.warmup)
        report["routes"][route] = result
        print(route, result["recall@200"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
