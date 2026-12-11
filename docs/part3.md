# Part 3 — Neural reranker

The reranker scores the two-tower model’s 200 candidates per shopper. It uses a PyTorch network with three inputs, one hidden layer of 32 units, and one output score. Training kept all positive candidates and sampled up to ten negatives per positive. The checkpoint also stores the feature means and scales fitted on those training pairs.

## Features

| Feature              | Definition                                                                                                                                        |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| Retrieval score      | The score from the two-tower candidate export.                                                                                                    |
| Seven-day popularity | `log(1 + purchase_count)` for the item during the seven days before the split cutoff. Purchases on the cutoff date are excluded.                  |
| Category affinity    | The share of the shopper’s most recent pre-cutoff purchases (up to 20) in the item’s `product_group_name`. Shoppers with no history receive zero. |

## Reproduce the run

Run these commands from the project root in the academy checkout. The input exports live under `runs/retrieval/<split>/hybrid/`. If the exports need to be regenerated, run the Part 2 trainer with `--split rerank_train`, `--split validation`, and `--split test` against the prepared H&M data.

```bash
python src/prepare_reranker_data.py

# The academy checkout provides runs/run_train.sh with the team GPU settings.
sed 's|^python -u src/train\.py$|python -u src/train_reranker.py --epochs 5 --seed 42|' runs/run_train.sh \
  | sbatch --job-name=reranker
```

After training completes, run the evaluator on `test`.

```bash
python src/evaluate_reranker.py
```

The trainer selects the checkpoint by NDCG@12 on `validation`. The submitted five-epoch run was Slurm job 85, and its best checkpoint was epoch 5. The trained weights and feature normalization are saved in the academy workspace at `runs/reranker/reranker.pt`. The full aggregate test report is at `report/part3_reranker_test.json` in that workspace.

## Inference

Import `load_reranker` and `rerank_candidates` from `src.reranker`. Load the checkpoint once. For each shopper, pass parallel arrays of item IDs, retrieval scores, raw seven-day purchase counts, and category affinity shares. The function applies the popularity log transform and the saved normalization and returns up to 12 unique ranked IDs. Use the existing item mapping when converting internal retrieval indices to catalog IDs.

```python
from src.reranker import load_reranker, rerank_candidates

model = load_reranker("runs/reranker/reranker.pt")
ranked = rerank_candidates(model, [101, 102], [0.9, 0.7], [23, 5], [0.4, 0.0])
```

## Held-out results

The September 16–22, 2020 test week included 68,984 shoppers. Both retrieval methods used the same 200 candidates per shopper. The popularity baseline used purchases from the seven days before the same cutoff.

| Method                      |      NDCG@12 |       MAP@12 |
| --------------------------- | -----------: | -----------: |
| Recent popularity           |     0.015757 |     0.008748 |
| Two-tower retrieval only    | **0.026282** | **0.014843** |
| Retrieval + neural reranker |     0.022001 |     0.012477 |
| Change from reranking       |    −0.004281 |    −0.002366 |

The reranker beat recent popularity and lowered NDCG@12 by 16.3% and MAP@12 by 15.9% relative to retrieval alone. The reported averages include 39,879 shoppers with no purchased item in the candidate pool. Both retrieval methods scored zero for that group. Recent popularity scored 0.005645 NDCG@12 and 0.003146 MAP@12 on the same group.
