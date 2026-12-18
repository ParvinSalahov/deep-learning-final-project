# Two-Stage Fashion Recommendation Engine

**AI Academy Deep Learning Cohort II · Team 12**

**Industry:** E-commerce

**Focus:** Recommender systems, neural retrieval and ranking, full-stack development, and MLOps

## Project status

The project delivered a two-stage fashion recommendation pipeline, offline H&M evaluations, a cold-start inference path, and a live storefront demo. The academic results are mixed: retrieval improved over recent popularity, but the neural reranker reduced top-12 quality, and the learned preference encoder did not beat simple cold-start baselines. These findings are part of the outcome, not evidence that every initial hypothesis succeeded.

The **offline research** uses H&M transaction and article metadata. The **public storefront** uses a synthetic catalog, simulated interactions, and synthetic model artifacts. H&M records and H&M-trained artifacts remain in the authorized academic environment and are not served by the public demo.

## Research question and methodology

The central question was whether neural reranking improves top-12 recommendation quality over two-tower retrieval, and what the added stages cost. Supporting experiments tested metadata representations for unseen products, simulated onboarding preferences against simple baselines, and approximate FAISS search against exact retrieval.

The H&M evaluation uses chronological seven-day purchase windows with cutoffs on September 2, 9, and 16, 2020. Each split uses only purchases strictly before its cutoff. The final September 16–22 test week was held out for reporting. Metrics include Recall@200, NDCG@12, and MAP@12. Hosted latency was measured separately on the synthetic storefront and must not be interpreted as H&M model-serving latency.

## Delivered system

1. **Data and item representations.** Prepared temporal splits, built popularity baselines, and trained item-ID, metadata, and hybrid item towers. The withheld-product experiment measured both hidden-only retrieval and competition in the full catalog.
2. **Personalized retrieval.** Trained a shopper tower and used FAISS to retrieve up to 200 candidates from a shared, normalized embedding space.
3. **Neural reranking.** Trained a lightweight MLP using retrieval score, recent item popularity, and shopper category affinity to produce a top-12 ordering.
4. **Cold-start and unified inference.** Added a preference encoder for selected metadata and favorite-item vectors, category matching, a pre-cutoff trending fallback, and warm/cold request routing.
5. **Synthetic storefront and operations.** Delivered a Cloudflare Worker/D1 storefront with an inference service, product browsing, favorites, preferences, a recommendation lab, and operational smoke/outage/latency checks.

See the [root README](README.md) for the architecture and results snapshot, and the [project report](report/report.pdf) for methodology, analysis, citations, and limitations.

## Main findings

| Evaluation | Result |
|---|---|
| Hybrid retrieval on the H&M test week | Recall@200 **0.2309**, compared with **0.1808** for seven-day popularity. |
| Reranking the same candidate set | NDCG@12 fell from **0.02628** to **0.02200** and MAP@12 from **0.01484** to **0.01248**. The reranker did not improve this held-out result. |
| Simulated H&M onboarding | Trending outperformed the preference encoder: Recall@200 **0.1820 vs. 0.0288**. Category matching also exceeded the encoder. The cohort was simulated from shoppers with pre-cutoff purchase histories, not genuinely new shoppers. |
| Withheld products | Metadata Recall@200 was **0.3132** when searching only hidden items, but **0.0335** when those items competed in the full catalog. |
| Approximate search | HNSW with `efSearch=1024` retained 99.996% of exact history neighbors and 97.63% of preference neighbors while reducing measured in-process p95 search latency. |

## Remaining work and interpretation

- The reranker should only be retained if a new validation experiment establishes a benefit. The current result does not isolate whether the regression came from features, sampling, calibration, or objective mismatch.
- The preference encoder needs a controlled validation ablation with training inputs matched to sparse onboarding fields and with/without popularity correction. Current evidence supports trending for guests and category matching as the stronger simple personalized baseline.
- The onboarding evaluation reconstructs preferences from existing histories; it is not a direct study of truly new shoppers entering their own choices.
- The public storefront is a systems demonstration on synthetic data. Its measurements do not establish H&M recommendation quality or a stable production latency guarantee.

Reproduction instructions, result artifacts, API details, and deployment checks are linked from the [root README](README.md). Access to the academic H&M dataset and training environment is required to reproduce the H&M experiments.
