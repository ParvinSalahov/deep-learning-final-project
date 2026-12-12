# Part 4 — Cold-start inference

`src/inference.py` exposes `UnifiedRecommender` and `ShopperRequest` as the single inference entry point. Requests use catalog article IDs (not internal item indices); `recent_purchases` must be ordered oldest to newest. Optional `age_norm` and `status_idx` use the existing shopper-feature encoding and default to `0`.

```python
from src.inference import ShopperRequest, UnifiedRecommender

recommender = UnifiedRecommender.from_artifacts(split="test", tower_kind="hybrid")
ranked_article_ids = recommender.recommend(
    ShopperRequest(
        selected_styles={"product_type_no": "Trousers", "colour_group_code": "Black"},
        favorites=[751471001],
    )
)
```

Warm requests use the shopper tower. Cold requests with style and/or favorite inputs use the preference encoder when its checkpoint is available. Requests without history or preferences receive the seven-day, pre-cutoff trending list. FAISS retrieves up to 200 candidates; an available reranker scores them with the existing three features and returns up to 12 items. If the reranker checkpoint is missing, retrieval scores rank the candidates. If the preference checkpoint is missing, favorite embeddings are pooled as a query and style-only requests use category-matched pre-cutoff popularity, with a metadata-vector adapter when no popular matches exist.

The index, item vectors, and tower checkpoint must come from the same `src/train.py` run under `runs/retrieval/<split>/<tower>/`. `from_artifacts` loads `two_tower_checkpoint.pt` beside `faiss_exact.index` and checks the requested split and tower kind. It also loads processed item mappings, metadata vocabularies, and purchases. Preference encoder checkpoints belong under `runs/preference_encoder/<split>/preference_encoder.pt` and must reference that same split and tower. Train the preference encoder with:

```bash
python src/train_preference_encoder.py --split rerank_train --tower hybrid
```

The training script simulates onboarding examples from purchases strictly before the selected cutoff and freezes the retrieval checkpoint's item tower.

## Onboarding evaluation and latency

After preparing the data and creating the retrieval, preference-encoder, and optional reranker checkpoints, run:

```bash
python src/evaluate_cold_start.py --split validation --tower hybrid --iterations 100 --batch-size 16
```

For each shopper with pre-cutoff history, the evaluator creates a simulated cold-start request from up to five recent distinct favorites and their product type, product group, and color. The request has no purchase history; test-week purchases are used only as labels. It reports Recall@200, NDCG@12, and MAP@12 for the preference pipeline, seven-day trending, and category matching on the same eligible cohort. The test split remains reserved for final evaluation.

The latency report includes mean, p50, p95, and p99 end-to-end times for single-user calls and request batches. It also reports per-request stage timings for shopper/preference encoding, FAISS, and reranking. Batch measurements are wall-clock times for `recommend_batch`, which currently processes requests sequentially; they describe batch submission latency rather than a vectorized-throughput optimization.
