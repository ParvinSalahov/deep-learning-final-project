# deep-learning-final-project

AI Academy Deep Learning Cohort II – Final Project

## Live demo

[ÉLAN](https://elan-fashion.alasgarovtimur.workers.dev) serves a synthetic collection.
Try a shopper in the [Recommendation Lab](https://elan-fashion.alasgarovtimur.workers.dev/lab).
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
