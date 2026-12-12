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
