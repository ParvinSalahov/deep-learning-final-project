# Two-Stage Fashion Recommendation Engine

**AI Academy Deep Learning Final Project · Team 12**

**Industry** — E-commerce

**Focus** — Recommender systems, neural retrieval and ranking, full-stack development, and MLOps

## Project statement

We will build and deploy a fashion discovery storefront that recommends products based on a shopper’s preferences and recent activity. A two-tower neural network will retrieve relevant products from the catalog, and a lightweight neural reranker will select the top 12. The storefront will include a recommendation lab that compares trending products, retrieval-only results, and reranked results for the same shopper.

Our research question is **how much does neural reranking improve top-12 recommendation quality over two-tower retrieval, and what does it cost in response time?** We will answer it through offline replay on the H&M dataset and end-to-end latency measurements on the hosted storefront.

## Product scope

- **Storefront.** Browse and filter the catalog, open product pages, save favorites, and explore **For You** and **Similar Items** recommendations.
- **New-shopper experience.** Show trending products to guests. As shoppers select styles or save products, use those signals to personalize the feed. Persist preferences and favorites across visits in the same browser.
- **Recommendation lab.** Compare the three recommendation methods for the same shopper and display offline quality metrics, cold-start results, and measured API latency.

## Model and data

1. **Candidate retrieval.** Train a PyTorch two-tower model on purchase histories and article metadata. The shopper tower encodes recent item history or selected style preferences. The item tower encodes products from their metadata. Precompute item embeddings and use a FAISS approximate nearest-neighbor index to retrieve up to 200 candidates per request.
2. **Neural reranking.** Train a small multilayer perceptron on candidates produced by the retrieval stage. It combines the retrieval score with features such as category affinity and recent item popularity, then returns the top 12 products. Generate training candidates from chronological snapshots so features and retrieval models use only information available at each cutoff.

The academic experiments will use **H&M Personalized Fashion Recommendations** transactions and article metadata. The public storefront will use a synthetic catalog, simulated interaction histories, and models trained on those histories. H&M data and its training artifacts will stay in the authorized academic environment. [Kaggle dataset](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data) · [Competition rules](https://www.kaggle.com/c/h-and-m-personalized-fashion-recommendations/rules)

## Architecture and deployment

| Component                   | Implementation                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Custom domain and HTTPS     | Attach the team’s domain or a subdomain to the storefront Worker as a Cloudflare Custom Domain. Cloudflare provisions the DNS records and TLS certificate. [Workers Custom Domains](https://developers.cloudflare.com/workers/configuration/routing/custom-domains/)                                                                                                                                                                                                                                    |
| Storefront and API          | One Cloudflare Worker serves the React and TypeScript build as static assets and handles `/api` routes on the same domain. The API supports catalog browsing, recommendations, similar items, preferences, favorites, and interaction events. [Workers static assets](https://developers.cloudflare.com/workers/static-assets/routing/single-page-application/)                                                                                                                                         |
| Application database        | Cloudflare D1 stores the synthetic catalog, shopper sessions, preferences, favorites, and interaction events. The Worker accesses the database through a D1 binding. The repository will include schema migrations and a demo seed script. [Cloudflare D1](https://developers.cloudflare.com/d1/)                                                                                                                                                                                                       |
| Training and offline replay | Use PyTorch and the academy GPU through Slurm for academic training runs. Version the weights, FAISS index, feature configuration, and evaluation results together.                                                                                                                                                                                                                                                                                                                                     |
| Live inference              | A FastAPI service on **Modal Starter** runs on two CPU cores with 4 GiB of memory and loads the PyTorch models and FAISS index at startup. The Worker calls it over HTTPS using credentials stored as Worker secrets. The service returns ranked product IDs, and the storefront matches them to the catalog served by the Worker from D1. [Modal web endpoints](https://modal.com/docs/guide/webhooks) · [Cloudflare Worker secrets](https://developers.cloudflare.com/workers/configuration/secrets/) |

We will aim to keep the demo within the Cloudflare Workers and D1 free tiers and Modal Starter’s included compute credits. The Modal CPU container scales to zero after idle periods. A recommendation request before the presentation can warm it up. Domain registration is a separate cost if the team needs to register a domain. [Workers pricing](https://developers.cloudflare.com/workers/platform/pricing/) · [D1 pricing](https://developers.cloudflare.com/d1/platform/pricing/) · [Modal pricing](https://modal.com/pricing)

## Evaluation

We will replay held-out seven-day purchase windows. For each window, shopper histories, item popularity, and other model features will use data available before the cutoff. We will compare recent popularity, two-tower retrieval, and retrieval plus neural reranking on the same evaluation windows and shoppers. The two model variants will use the same candidate sets so the ranking comparison isolates the effect of the reranker. [Kaggle evaluation protocol](https://www.kaggle.com/c/h-and-m-personalized-fashion-recommendations/)

| Measure            | What we will report                                                                                                                                                                |
| ------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Recall@200         | The share of relevant purchases captured in the retrieval candidate set.                                                                                                           |
| NDCG@12 and MAP@12 | Top-12 ranking quality for each method and the change from adding the reranker.                                                                                                    |
| Cold-start quality | Results for shoppers with no or limited purchase history, plus a controlled test on catalog items with no training interactions.                                                   |
| p95 API latency    | The 95th-percentile round-trip time from a client to the Cloudflare API and back, including D1 and Modal. Report warm requests and cold starts separately at a stated concurrency. |

## Deliverables and completion criteria

1. A live storefront on the custom HTTPS domain that persists a shopper’s preferences and favorites in D1 and serves top-12 recommendations through Modal.
2. A recommendation lab that compares all three methods and presents the measured quality and latency trade-offs.
3. Reproducible training and offline replay scripts, versioned model and index artifacts, and an evaluation report with cold-start and latency results.
4. A repository with the storefront, Worker API, inference service, D1 migrations, synthetic seed data, and instructions for local development and deployment.
