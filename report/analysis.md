# Results Analysis

## Why the Neural Reranker Underperformed
- On the held-out H&M cohort (68,984 shoppers), **Two-tower retrieval** achieved NDCG@12 = `0.026282` and MAP@12 = `0.014843`.
- Adding the **neural reranker** lowered NDCG@12 to `0.022001` (-16.3%) and MAP@12 to `0.012477` (-15.9%).
- **Why:** The two-tower model is already trained directly with contrastive loss on the same shopper–item interactions. The reranker reorders the fixed top-200 pool using a simpler pointwise/feature-based objective without adding strong new real-time context signals, which introduces noise into the already well-ordered retrieval ranking.

## Why the Preference Encoder Underperformed
- In simulated onboarding (63,412 shoppers), Recall@200 was `0.028822` for the preference encoder, `0.034550` for category matching, and `0.182025` for trending.
- **Why:** Two main causes:
  1. **Training vs. inference input mismatch:** At inference, users pick sparse style/color labels without purchase history, while the encoder was originally trained on denser item metadata from seed purchases.
  2. **Loss bias against popular items:** In-batch contrastive loss without popularity correction (log-share debiasing) pushes frequent best-sellers down during training, hurting Recall@200 on cold-start shoppers.