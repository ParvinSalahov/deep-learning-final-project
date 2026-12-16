# Part 1: text for the paper

About 400 words, ready to paste into the team's IEEE paper. The last three sentences of "Item tower" describe the loss, which Part 2 also uses, so keep them in one place only.

## For "Data and method"

**Data and splits.** We use the H&M dataset [1]: 31.8 million purchases of 105,542 products by 1.37 million customers between September 2018 and September 2020. A model trains on the four weeks before a cutoff date and predicts the next seven days. No purchase from the cutoff onward is used as an input. Cutoffs on 2, 9 and 16 September 2020 give the reranker's training week, the validation week and the test week. We evaluate all 68,984 customers who bought something in the test week, including 5,572 with no earlier purchase. The baseline recommends the best-sellers of the previous seven days.

**Item tower.** The item tower maps a product to a 128-dimensional unit vector. The metadata version passes 11 catalog fields, the product's approximate age and a TF-IDF summary of its name and description through a small network. The hybrid version adds a learned correction for each product. Corrections start at zero and are switched off half the time during training, so a product without sales keeps its metadata vector. We compare both with a tower that learns one vector per product ID and nothing else. Each tower is trained together with the shopper tower using in-batch softmax. Best-sellers appear as negatives more often than other products. To correct for this, we subtract the logarithm of each product's share of training purchases from its score [2].

## For "Results"

**Item towers.** The hybrid tower reaches a Recall@200 of 0.228, against 0.224 for the ID tower, 0.214 for the metadata tower and 0.181 for the baseline.

**New products.** In the test week, 37% of purchases were products that had been on sale for four weeks or less. To test products with no sales at all, we hid 10% of them (10,407 items) from training and evaluated the 14,503 shoppers who bought one. When only hidden items are searched, the metadata and hybrid towers reach a Recall@200 of 0.313. The ID tower scores 0.018, no better than chance at 0.019. When the whole catalog is searched, the hybrid tower drops to 0.026, because established products take most of the 200 places. These shoppers are a different group from the full test week, so the two sets of scores should not be compared.

**Synthetic demo.** The public website uses no H&M data. It runs on a generated shop with 1,735 products, 20,000 shoppers and 189,271 purchases, split by date in the same way. Its scores say nothing about performance on H&M.

## Table, if there is room

Item towers in the test week, 68,984 shoppers. Tower scores are averages of three training runs.

| Method | Recall@200 | NDCG@12 | MAP@12 |
|---|---|---|---|
| Best-sellers, last 7 days | 0.1808 | 0.0158 | 0.0087 |
| Item-ID tower | 0.2238 | 0.0259 | **0.0150** |
| Metadata tower | 0.2142 | 0.0255 | 0.0143 |
| Hybrid tower | **0.2282** | **0.0263** | 0.0148 |

The final system's own run scores a Recall@200 of 0.2309 ([part2_retrieval_test_hybrid.json](part2_retrieval_test_hybrid.json)). Use that number in the paper's main table, and 0.228 only when comparing item towers.

## References

[1] H&M Group, "H&M Personalized Fashion Recommendations," Kaggle, 2022. [Online]. Available: https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations

[2] X. Yi, J. Yang, L. Hong, D. Z. Cheng, L. Heldt, A. Kumthekar, Z. Zhao, L. Wei, and E. Chi, "Sampling-bias-corrected neural modeling for large corpus item recommendations," in *Proc. 13th ACM Conf. Recommender Systems*, 2019, pp. 269–277, doi: 10.1145/3298689.3346996.
