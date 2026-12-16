# Part 1: data splits, popularity baseline and item tower

This page covers the H&M experiments. The public site's data and database are in [part1_demo.md](part1_demo.md), and the text for the paper is in [part1_paper.md](../report/part1_paper.md).

**Use the hybrid tower.** Its top 200 contain 23% of what shoppers go on to buy, against 18% for the popularity baseline. It can also recommend products that nobody has bought yet, which the item-ID tower can't.

## Results

Scores are for the test week, 16–22 September 2020 (68,984 shoppers). Tower scores are averages of three training runs.

| Method | Recall@200 | NDCG@12 | MAP@12 | Recall@200, skipping discontinued items |
|---|---|---|---|---|
| Popularity, last 7 days | 0.181 | 0.0158 | 0.0087 | |
| Item-ID tower | 0.224 | 0.0259 | **0.0150** | 0.224 |
| Metadata tower | 0.214 | 0.0255 | 0.0143 | 0.228 |
| **Hybrid tower** | **0.228** | **0.0263** | 0.0148 | **0.234** |

About 70% of the catalog has stopped selling. Leaving those items out of the search helps the metadata and hybrid towers, because metadata alone can't tell a discontinued item from a current one.

### Products the towers have never seen

We hid 10% of products, in every color, from training (10,407 items). Then we tried to recommend them to the 14,503 shoppers who bought one in the test week.

| Tower | Recall@200, searching everything | Recall@200, searching only hidden items |
|---|---|---|
| Random guessing | 0.002 | 0.019 |
| Item-ID | 0.000 | 0.018 |
| Metadata | **0.033** | **0.313** |
| Hybrid | 0.026 | **0.313** |

The item-ID tower does no better than guessing. The metadata and hybrid towers pick the right hidden items, but best-sellers still crowd most of them out of a search of the whole catalog.

Full numbers are in [part1_baseline.json](../report/part1_baseline.json) and [part1_results.json](../report/part1_results.json).

## How the towers work

- **Item-ID** learns one vector per item. It learns how well each item sells, but an item with no sales keeps a random vector.
- **Metadata** embeds 11 catalog fields such as category, color and garment type, adds the product's age and a summary of its description, and mixes them in a small network. H&M numbers products roughly in release order, so the product number gives the age. Adding it nearly doubled the tower's recall on the validation week.
- **Hybrid** starts from the metadata vector and adds a learned correction for each item. Items with no sales get no correction.

## Run it

Put the three H&M CSVs in `data/raw`, then run these from the project root:

```
pip install -r requirements.txt
python src/prepare_data.py                                    # about 2 minutes
python src/popularity_baseline.py
python src/train_item_tower.py --tower hybrid --split test    # about 1 minute on a GPU
python src/compare_item_towers.py                             # every tower score above, about 20 minutes on a GPU
python -m pytest
```

`prepare_data.py` should end with "Data matches the team's version". If it doesn't, your files differ from everyone else's and scores won't be comparable.

## Splits

Each split predicts seven days and only uses purchases made before them. The dates are in [contract.yaml](../configs/contract.yaml).

| Folder in `data/processed/` | Week to predict (2020) | Use it for |
|---|---|---|
| `rerank_train/` | 2–8 September | training the reranker (Part 3) |
| `validation/` | 9–15 September | tuning |
| `test/` | 16–22 September | final scores only |

Each folder contains:

- `train_data.npz`, `train_targets.json`: the four weeks before, for training retrieval
- `test_data.npz`, `test_targets.json`: the week to predict
- `popularity_top200.npy`: the best-sellers of the week before
- `on_sale.npy`: the items worth searching, without discontinued ones

Only use a model on a split if it was trained on that same folder's `train_` files. Otherwise it may already have seen the answers.

## Files for the other parts

| File | What it is | Useful for |
|---|---|---|
| `data/processed/idx_to_article.npy`, `article_mapping.json` | item index ↔ article_id (0 is padding) | everyone |
| `data/processed/item_features.npy`, `item_features.json` | each item's category, color and so on, and what the codes mean | Parts 3 and 4 |
| `data/processed/purchases.npz` | every purchase as day, customer and item | Part 3 (recent popularity) |
| `runs/item_tower/<split>/<tower>/towers.pt` | trained item and shopper towers; open with `load_towers` in `train_item_tower.py` | Parts 2 and 4 |
| `runs/item_tower/<split>/<tower>/item_embeddings.npy` | every item's vector | Parts 2 and 4 |
| `src/metrics.py` | Recall@200, NDCG@12 and MAP@12 | everyone |

Always take the item and shopper towers from the same `towers.pt`. Vectors from different training runs are not comparable.

## Suggested changes to src/train.py (Part 2)

On the test week, `train.py` currently scores 0.060 Recall@200, below the popularity baseline. With the changes below it scores 0.232.

The main cause is the loss. Best-sellers appear as wrong answers far more often than other items, so the model learns to avoid them. Subtracting `log_share` cancels that out.

```diff
+from item_tower import build_item_tower
...
-    item_tower = ItemEmbeddingTower(num_items=num_items, embed_dim=embed_dim).to(device)
+    item_tower = build_item_tower("hybrid", embed_dim=embed_dim).to(device)
+    counts = torch.bincount(torch.tensor([item for _, item in train_ds.samples]), minlength=num_items + 1)
+    log_share = (counts / counts.sum()).clamp(min=1e-12).log().to(device)
...
-                logits = (shopper_emb @ pos_item_emb.T) / temperature
+                logits = (shopper_emb @ pos_item_emb.T) / temperature - log_share[pos_item_b]
...
     # Export all catalog item embeddings
+    item_tower.eval()   # otherwise dropout distorts the exported vectors
     with torch.no_grad():
```

In `configs/shopper_config.yaml`:

```diff
-  processed_dir: "data/processed"
+  processed_dir: "data/processed/test"
...
-  batch_size: 256
-  lr: 0.001
-  epochs: 5
+  batch_size: 4096
+  lr: 0.002
+  epochs: 4
```

After this, run `prepare_data.py` instead of `data.py`, which would overwrite the new splits.
