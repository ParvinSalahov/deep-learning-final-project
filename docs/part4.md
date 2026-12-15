# Part 4 — Cold-start inference

## Calling the model from the project root

Start Python in the repository root with the project dependencies installed. The package import works without adding `src` to `PYTHONPATH`. Load the model once at service startup and reuse it across requests. This example exercises the demo settings on the academy validation artifacts. The public demo will need its own synthetic catalog and trained artifacts.

```python
from pathlib import Path
import yaml
from src.inference import ShopperRequest, UnifiedRecommender

settings = yaml.safe_load(Path("configs/demo_inference.yaml").read_text(encoding="utf-8"))
model = UnifiedRecommender.from_artifacts(split="validation", **settings)
guest = model.recommend(ShopperRequest())
by_style = model.recommend(ShopperRequest(selected_styles={"product_type_no": "Trousers"}))
# Use known catalog IDs from the guest list to simulate two other requests.
by_favorite = model.recommend(ShopperRequest(favorites=guest[:2]))
returning = model.recommend(ShopperRequest(recent_purchases=guest[:3]))
```

Requests and responses use catalog article IDs. Order `recent_purchases` from oldest to newest. Optional `age_norm` and `status_idx` use the existing shopper-feature encoding and default to zero. History takes precedence over preferences. The shopper tower handles history, the preference encoder handles styles or favorites, and guests get seven-day trending items without a FAISS search.

FAISS retrieves up to 200 candidates for personalized requests. The reranker selects up to 12 items. If the reranker checkpoint is absent, retrieval scores determine the order. If the preference encoder is absent, inference uses pooled favorite embeddings or style-matched popularity with a metadata fallback. The benchmark requires both learned checkpoints.

`from_artifacts` defaults to `index_type="exact"` for reproducible offline evaluation. Set `index_type="hnsw"` for approximate search. The loader checks the requested file, FAISS index class, inner-product metric, dimension and item count before accepting requests. Both index files belong alongside the split's tower and item embeddings.

## Choosing the serving index

Use **HNSW with `efSearch=1024`** for the demo. [Demo settings](../configs/demo_inference.yaml) keep the existing 200 candidates and hybrid tower. In the wider search, p95 inference fell from 7.29 to 4.89 ms for history requests and from 6.22 to 4.45 ms for preferences relative to paired exact search. The narrower search was faster and returned slightly higher purchase recall in this replay, but only 70.84% of exact preference candidates. The wider setting preserved 97.63% of those candidates while keeping purchase recall close to exact search. Recheck this trade-off after training on the synthetic catalog.

| Validation request | Search | Recall@200 | Overlap | FAISS p95 (ms) | Inference p95 (ms) |
| --- | --- | ---: | ---: | ---: | ---: |
| History | Exact, run 160 | 0.216607 | 100% | 4.31 | 6.27 |
| History | HNSW 128 | 0.216761 | 98.54% | 0.39 | 2.42 |
| History | Exact, run 161 | 0.216607 | 100% | 4.49 | 7.29 |
| History | HNSW 1024 | 0.216598 | 99.996% | 2.12 | 4.89 |
| Preferences | Exact, run 160 | 0.028127 | 100% | 4.35 | 6.10 |
| Preferences | HNSW 128 | 0.029474 | 70.84% | 0.52 | 2.30 |
| Preferences | Exact, run 161 | 0.028127 | 100% | 4.32 | 6.22 |
| Preferences | HNSW 1024 | 0.028272 | 97.63% | 2.53 | 4.45 |

The [128 report](../report/inference_validation.json) and [1024 report](../report/inference_validation_ef1024.json) include smoke checks with both indexes. Purchase history, styles only, favorites only, styles with favorites, and guest requests each returned **12 unique, valid catalog IDs**. The three preference cases used the learned encoder. The guest used trending.

Run the comparisons from the project root in the academy virtual environment. Each command requires the hybrid validation run, including `faiss_exact.index` and `faiss_hnsw.index`, the validation preference encoder and the Part 3 reranker.

```bash
python -m src.benchmark_inference
python -m src.benchmark_inference --hnsw-ef-search 1024 --output report/inference_validation_ef1024.json
```

Each run uses the same 66,624 validation shoppers for two scenarios. The first uses real pre-cutoff purchase histories and saved shopper features. The second simulates onboarding by hiding history and supplying favorites and styles. For each scenario the benchmark encodes every request once and searches both indexes with the same vectors. **Recall@200** measures the share of next-week purchases retrieved. **Overlap** measures the share of exact neighbors also returned by HNSW. These can move in different directions because an approximate search can retrieve a purchased item that fell outside the exact top 200.

Latency uses separate single requests at concurrency one. Each index gets 20 warmups followed by the same 512 sampled shoppers per scenario (seed 42), alternating index order. The academy machine ran PyTorch on CUDA and FAISS on four CPU threads. Inference time includes encoding, search, reranking and catalog ID conversion. Model loading, the network, Cloudflare, D1 and Modal are outside this measurement.

## Reproduce the onboarding experiment

Use the prepared academy data and the Part 3 checkpoint at `runs/reranker/reranker.pt`. For each split, `two_tower_checkpoint.pt`, `item_embeddings.npy` and `faiss_exact.index` must come from the same Part 2 run under `runs/retrieval/<split>/hybrid/`. Training freezes that split's item tower. It creates up to five examples per shopper from distinct purchases strictly before the cutoff. Each example uses up to five earlier items to predict the next distinct item.

Run the following in Bash from the project root inside an academy Slurm allocation with the team virtual environment activated. Training writes `runs/preference_encoder/<split>/preference_encoder.pt`. Evaluation writes `report/part4_cold_start_<split>.json`. Keep the trained weights and shopper data on the academy server.

```bash
run_split() {
  python -u src/train_preference_encoder.py --split "$1" --tower hybrid \
    --epochs 5 --batch-size 2048 --max-favorites 5 --max-examples-per-shopper 5 \
    --field-dim 32 --hidden-dim 256 --temperature 0.07 --lr 0.001 --seed 42 || return 1
  python -u src/evaluate_cold_start.py --split "$1" --tower hybrid --iterations 100 --batch-size 16
}
run_split validation
```

Review the validation comparison and freeze the settings before the single held-out run. The test run trains a fresh preference encoder with the test tower and purchases before September 16, 2020. The September 16–22 purchases supply evaluation labels only.

```bash
run_split test
```

The evaluator requires the learned checkpoint, checks that it loaded in evaluation mode and stops if any eligible request uses a fallback. The loader checks split, tower kind and cutoff. For checkpoints produced by this trainer it also verifies the SHA-256 fingerprint of the frozen tower file. The JSON records both checkpoint fingerprints, training settings, number of training pairs, ranking method and count of requests served by the learned encoder.

## How to read the comparison

All three methods use the same shoppers within each week. Eligible shoppers bought something that week and had at least one earlier purchase. The evaluator hides their histories and simulates onboarding with up to five recent distinct favorites plus the most recent item's product type, group and color. Shoppers with no prior purchases cannot provide these simulated inputs. Shoppers whose recommendations miss every purchase still count in the averages.

- **Preference encoder** retrieves 200 items by exact FAISS inner product. Recall@200 uses these candidates. NDCG@12 and MAP@12 use the Part 3 reranker's top 12. With purchase history hidden, its category-affinity feature is zero.
- **Trending** ranks products by purchase count over the seven days before the cutoff.
- **Category matching** uses that same seven-day popularity ordering restricted to items matching every selected field. Unfilled slots count as misses.

## Results

Seven-day trending led all three metrics on the held-out week. Category matching led the two top-12 metrics on validation. The learned pipeline trailed both baselines on both weeks, including at retrieval before reranking.

| Week in September 2020 | Method                        |   Recall@200 |      NDCG@12 |       MAP@12 |
| ---------------------- | ----------------------------- | -----------: | -----------: | -----------: |
| Validation, 9–15       | Preference encoder + reranker |     0.028127 |     0.002379 |     0.001253 |
| Validation, 9–15       | Trending                      | **0.167480** |     0.012617 |     0.006621 |
| Validation, 9–15       | Category matching             |     0.033039 | **0.012722** | **0.008399** |
| Test, 16–22            | Preference encoder + reranker |     0.028822 |     0.003014 |     0.001746 |
| Test, 16–22            | Trending                      | **0.182025** | **0.015891** | **0.008824** |
| Test, 16–22            | Category matching             |     0.034550 |     0.013056 |     0.008631 |

- [Validation report](../report/part4_cold_start_validation.json) covers 66,624 of 72,019 shoppers. Slurm jobs 156 and 157 trained on 4,927,964 pre-cutoff pairs and evaluated the resulting encoder.
- [Held-out report](../report/part4_cold_start_test.json) covers 63,412 of 68,984 shoppers. Job 159 trained on 4,947,500 pre-cutoff pairs with the same settings, verified the data fingerprints and matching checkpoints, then evaluated once. Both runs used the learned encoder for every eligible request.

These scores measure simulated onboarding. A limitation is that training supplies full metadata rows for past favorites, while evaluation supplies three individual style selections from the latest favorite. A future validation experiment could align those inputs to measure the effect of this difference.

## In-process latency

The latency report includes mean, p50, p95, and p99 end-to-end times for single-user calls and request batches. It also reports per-request stage timings for shopper/preference encoding, FAISS, and reranking. Batch measurements are wall-clock times for `recommend_batch`, which currently processes requests sequentially; they describe batch submission latency rather than a vectorized-throughput optimization.
