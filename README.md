# Team 12 — Two-Stage Fashion Recommendation

Team 12 studies personalized fashion discovery through **candidate retrieval**, **ranking**, and **cold-start recommendation**. The academic experiments use the H&M Personalized Fashion Recommendations dataset. The public storefront is a separate demo built with a synthetic catalog and synthetic model artifacts; it does not serve H&M records or H&M-trained models. Keep H&M data and training artifacts in the authorized academic environment.

**Live synthetic demo:** [ÉLAN storefront](https://wearelan.store/) · [Recommendation Lab](https://wearelan.store/lab)

**Project deliverables:** [IEEE-style project report](report/report.pdf) · [Contribution report](contribution_report.pdf) · [Presentation](presentation/presentation.pdf) · [Speaker notes](presentation/presentation_notes.md)

## Recommendation flow

```text
Recent purchases ──> shopper tower ─────────┐
Styles/favorites ──> preference encoder ───┴─> FAISS top 200 ─> reranker ─> top 12
No history or preferences ─────────────────────> pre-cutoff trending fallback
```

The shopper tower and preference encoder map inputs into the item tower's shared embedding space. FAISS retrieves up to 200 products; the neural reranker orders personalized candidates for the final 12. Guests receive a pre-cutoff trending list. Category matching is evaluated as a simple cold-start baseline.

## Project guide

| Part | Scope | Guide and evidence |
|---|---|---|
| 1 — Data and item representations | Temporal preparation, popularity baseline, item towers, withheld-product test | [Part 1 guide](docs/part1.md) · [archived results](runs/exports/part1_results.json) |
| 2 — Shopper retrieval | Shopper tower, contrastive training, FAISS, hybrid retrieval | [Part 1 artifact hand-off](docs/part1.md#files-for-the-other-parts) · [test results](runs/exports/part2_retrieval_test_hybrid.json) |
| 3 — Reranking | Candidate features, training, inference, held-out comparison | [Part 3 guide](docs/part3.md) · [test results](runs/exports/part3_reranker_test.json) |
| 4 — Cold start and inference | Preference encoder, baselines, unified inference, latency | [Part 4 guide](docs/part4.md) · [test results](runs/exports/part4_cold_start_test.json) |
| Synthetic storefront | Demo data, model setup, database, UI integration | [Demo guide](docs/part1_demo.md) |
| Operations | Reproducibility, clean rebuild, outage/recovery checks | [Production checks](docs/production-checks.md) · [recorded metric index](runs/exports/README.md) |

## Results at a glance

The held-out H&M test predicts purchases during **September 16–22, 2020**, using interactions strictly before the September 16 cutoff. The onboarding evaluation uses a different, history-eligible cohort. Full snapshots are in [`runs/exports/`](runs/exports/).

| Experiment | Main result |
|---|---|
| Hybrid retrieval vs. seven-day popularity | Recall@200: **0.2309 vs. 0.1808** across 68,984 test shoppers. |
| Reranking the same candidates | Retrieval-only NDCG@12 **0.02628**, MAP@12 **0.01484**; reranking lowers them to **0.02200** and **0.01248** (about **16.3%** and **15.9%** lower). |
| Simulated cold-start onboarding | On 63,412 eligible shoppers, trending beats the preference encoder on Recall@200 (**0.1820 vs. 0.0288**), NDCG@12 (**0.01589 vs. 0.00301**), and MAP@12 (**0.00882 vs. 0.00175**). Category matching also beats the encoder. Onboarding signals were reconstructed from pre-cutoff histories, not entered by new users. |
| Withheld products | Metadata Recall@200 is **0.3132** when search is limited to hidden items, but **0.0335** in the full catalog. Representing an unseen item does not ensure it competes successfully for candidate slots. |

These are historical purchase-prediction results, not measures of customer satisfaction. Hosted latency describes the separate synthetic storefront—not an H&M model service—and is measured in [production checks](docs/production-checks.md).

## Reproduce the H&M results

Use Python **3.11–3.13** in a fresh environment. Install the pinned packages:

```sh
python -m pip install -r requirements.txt -r requirements-api.txt
```

For CPU-only Linux, install `torch==2.7.1` from the PyTorch CPU index first. For the full experiment, use a CUDA-capable PyTorch build on an allocated GPU; the original runs used a 20 GB Academy GPU slice.

```sh
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
```

Accept the [H&M competition rules](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data) and extract `articles.csv`, `customers.csv`, and `transactions_train.csv` into `data/raw/`. Images are not needed. Keep the data and trained artifacts private. From the repository root:

```sh
python src/reproduce.py
```

This prepares the data, runs popularity and hybrid retrieval, selects the reranker on validation, and evaluates the final week. Every run gets an isolated `runs/hm-*/` directory with configs, artifacts, and JSON metrics. It does not need existing checkpoints, D1 credentials, or a Modal account. New runs use seed 42; training and approximate search may vary by hardware and initialization.

- `python src/reproduce.py --all` also runs item-tower comparisons, preference-encoder experiments, and the validation HNSW benchmark (`efSearch=1024`). Hosted latency is measured separately.
- `python src/reproduce.py --synthetic` runs a generated-data smoke test only; it is not an H&M evaluation.
- [Archived metrics](runs/exports/) are snapshots of recorded experiments, not newly reproduced training runs.

## Local synthetic storefront

Use Node.js **22.19 or later** for the full synthetic-data/local-D1 generator. From the repository root:

```sh
npm ci
npm --prefix frontend ci
cp -n .env.example .env
# Set MODAL_API_KEY in .env to a key for the matching inference service.
npm run db:local
npm run build
npm run dev
```

Open the Wrangler URL printed in the terminal. The browser talks to the Worker; the Worker keeps `MODAL_API_KEY` server-side. Never put service keys in frontend code or commit `.env`. For data generation, full model setup, and recovery checks, follow the [demo guide](docs/part1_demo.md) and [production checks](docs/production-checks.md).

Run Python tests in an environment installed from both requirements files:

```sh
python -m pytest -q
```

The local FastAPI service uses synthetic artifacts. Follow the [demo guide](docs/part1_demo.md) to train or restore them, then:

```sh
python src/export_demo.py
export INFERENCE_API_KEY="your-local-only-key"
python -m uvicorn src.api.app:app --port 8100
```

Set the same local-only value as `MODAL_API_KEY` in `.env`, then run Wrangler with `npm run dev -- --var MODAL_URL:http://127.0.0.1:8100`. The browser smoke test requires Edge and a running Worker: `node tests/storefront.mjs http://127.0.0.1:<port>`.

## CPU inference with Docker

First build the synthetic bundle as described in [production checks](docs/production-checks.md), through `python src/export_demo.py`. The image contains neither model files nor API keys; mount the bundle read-only and supply a private key through the environment:

```sh
docker build -t elan-inference:submission .
export INFERENCE_API_KEY="your-local-only-key"
docker run --rm -p 127.0.0.1:8000:8000 \
  -e INFERENCE_API_KEY \
  -v "${PWD}/bundle/synthetic-v2:/models:ro" \
  elan-inference:submission
```

Check readiness at [127.0.0.1:8000/ready](http://127.0.0.1:8000/ready); it should report 1,735 products. Use [FastAPI docs](http://127.0.0.1:8000/docs) to send `POST /recommend`, with the same key in `x-api-key` and `{}` as a guest request.

## API and operations

The browser-facing Worker uses an anonymous HttpOnly session cookie; it does not expose the model-service key.

| Method and path | Purpose |
|---|---|
| `GET /api/catalog`, `GET /api/profile` | Read catalog and create/read visitor profile. |
| `POST /api/preferences` | Save `styles` and `colors` arrays. |
| `POST /api/favorite`, `POST /api/view` | Save/remove a favorite or record a product view. |
| `GET /api/recommend`, `GET /api/compare` | Return recommendations or compare methods; optional `persona` selects a demo shopper. |
| `GET /api/similar/{product_id}` | Find similar products. |

The inference service provides `GET /health` and `GET /ready`; `POST /recommend`, `POST /compare`, and `GET /similar/{product_id}` require `X-API-Key`. Deployment, secrets, and troubleshooting are covered in [production checks](docs/production-checks.md) and the [demo guide](docs/part1_demo.md#putting-it-on-cloudflare).
