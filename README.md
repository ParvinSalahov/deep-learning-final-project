# deep-learning-final-project

AI Academy Deep Learning Cohort II – Final Project

## Reproduce the H&M results

From a clean checkout, use a fresh Python 3.11–3.13 environment. Install
the pinned packages with `python -m pip install -r requirements.txt -r requirements-api.txt`.
For CPU-only Linux, install `torch==2.7.1` first using
`python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu`.
For the full experiment, use a CUDA-capable PyTorch build on an allocated
GPU. The original runs used a 20 GB Academy GPU slice.

Accept the [H&M competition rules](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data)
and extract `articles.csv`, `customers.csv` and `transactions_train.csv` into
`data/raw/`. Images are unnecessary. Keep the data and trained artifacts private.
Run the headline experiment from the repository root with one command.

```sh
python src/reproduce.py
```

This verifies the prepared data fingerprints, calculates popularity, trains
hybrid retrieval for each cutoff, selects the reranker on validation and
evaluates the final week. Each run has a fresh `runs/hm-*/` directory with
configs, processed data, model artifacts and JSON metrics in `report/`.
No existing checkpoints, D1 credentials or Modal account are needed.

| Held-out method (68,984 shoppers) | NDCG@12 | MAP@12 |
| --- | ---: | ---: |
| Recent popularity | 0.015757 | 0.008748 |
| Retrieval | 0.026282 | 0.014843 |
| Retrieval + reranking | 0.022001 | 0.012477 |

Original exact retrieval Recall@200 was 0.230874. Compare fresh measurements
with the [archived metrics](runs/exports/). The original retrieval trainer
did not explicitly set a seed. New runs set seed 42. Training and approximate
search can differ by hardware and initialization.

- `python src/reproduce.py --all` also runs the item tower comparison,
  preference encoder experiments and validation HNSW benchmark at efSearch 1024.
  Hosted latency needs a live service and is measured [separately](docs/production-checks.md).
- `python src/reproduce.py --synthetic` exercises training and ranking on
  generated data without Kaggle access. Use it for a smoke test only.

## CPU inference with Docker

Build the synthetic bundle following the [clean rebuild instructions](docs/production-checks.md)
through `python src/export_demo.py`. The API reads the bundle from a read-only
mount. Set `INFERENCE_API_KEY` in the shell to a private test value before
starting the server. The image contains neither the key nor model files.

```sh
docker build -t elan-inference:submission .
docker run --rm -p 127.0.0.1:8000:8000 -e INFERENCE_API_KEY -v "${PWD}/bundle/synthetic-v2:/models:ro" elan-inference:submission
```

Open [readiness](http://127.0.0.1:8000/ready) to check for 1,735 products.
Use [FastAPI docs](http://127.0.0.1:8000/docs) to send a POST to
`/recommend` with the same key in `x-api-key` and `{}` for a guest.

## Live demo

[ÉLAN](https://wearelan.store/) serves a synthetic collection.
Try a shopper in the [Recommendation Lab](https://wearelan.store/lab).
The offline H&M results are separate from the live rankings.

See [production checks](docs/production-checks.md) for a clean rebuild, simulated outage and hosted latency measurements.

## Run the storefront

Use Node 22 or later. From the repository root, install packages and initialize the local simulator.

```sh
npm ci
npm --prefix frontend ci
npm run db:local
npm run build
npm run dev
```

Before starting Wrangler, put the deployed service's MODAL_API_KEY in an ignored
`.env` file at the root. Never expose it to the Next.js client. Rebuild after
changing the UI. Run `node tests/storefront.mjs http://127.0.0.1:8787` with Edge
installed, using the port printed by Wrangler. The test creates an isolated visitor.

## Model and API

Follow [demo training](docs/part1_demo.md) or restore the synthetic inputs listed in
[src/export_demo.py](src/export_demo.py) under demo/. From the root, install
requirements.txt and requirements-api.txt, run `python src/export_demo.py` and
set INFERENCE_API_KEY in the process environment. Run
`python -m uvicorn src.api.app:app --port 8100`. For local-only testing, pass
`--var MODAL_URL:http://127.0.0.1:8100` to Wrangler and use a matching local key.
Run `python -m pytest -q` for Python tests.

The browser reads GET /api/catalog and GET /api/profile. The latter starts an
anonymous session. POST /api/preferences accepts styles and colors arrays.
POST /api/favorite accepts a string id and boolean saved. POST /api/view accepts
an id. GET /api/recommend, /api/similar/{id} and /api/compare use that cookie.
The comparison accepts an optional persona from the profile response or Guest.
History uses the shopper tower, preferences use the learned encoder and guests
get trending items. Both personalized lists share the same HNSW candidates.
Stage times exclude networking. Round trip measures one combined request.

## Deploy

1. Export the synthetic bundle. Install and authenticate the Modal CLI. Configure
   the Modal secret recsys-api-secret with INFERENCE_API_KEY and run
   `python -m modal deploy modal_app.py`. Check /ready for 1,735 products.
2. Authenticate Wrangler. For a new account create fashion-demo, update the D1
   ID and MODAL_URL in the root wrangler.jsonc, apply migrations with
   `npx wrangler d1 migrations apply fashion-demo --remote` and seed once with
   `npx wrangler d1 execute fashion-demo --remote --file database/seed.sql`.
   The existing deployment already has these tables. Reseeding resets demo personas.
3. Run `npm run deploy`. For a new Worker set MODAL_API_KEY via
   `npx wrangler secret put MODAL_API_KEY` using the matching Modal secret.
   Verify the deployment with `node tests/storefront.mjs https://your-worker-host`.
   The model runs on CPU with one container and scales down after idle time.
