# Storefront frontend

This Next.js app builds the static storefront served by the Cloudflare Worker. For the project overview, architecture, synthetic-data boundary, and repository-level quickstart, see the [root README](../README.md).

## Frontend development

From the repository root, install both dependency sets, initialize the local D1 database, then build the static frontend:

```sh
npm ci
npm --prefix frontend ci
npm run db:local
npm run build
```

Run the app through Wrangler at the repository root with `npm run dev`; the Worker handles `/api/*` requests and serves the exported frontend assets. Configure `MODAL_API_KEY` in the ignored root `.env` file for recommendation calls. Keep secrets out of browser code and commits.

The browser routes, local model API, browser smoke tests, deployment, and operational checks are documented in the [root README](../README.md) and [production checks](../docs/production-checks.md).
