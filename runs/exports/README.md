# Recorded experiment metrics

These are snapshots of the eleven JSON metric files in `report/` at commit
`70cc3b63cbf24b6537eef701a339d15a6b32391b`. They contain recorded results,
not new training runs or reconstructed epoch histories.

- `part1_*` records popularity and item-tower experiments.
- `part2_*` records retrieval by cutoff, including exact and approximate FAISS.
- `part3_*` records the final comparison on the same 68,984 shoppers.
- `part4_*` records validation and test cold-start experiments.
- `inference_*` contains validation measurements for HNSW settings 128 and 1024.
- `production_latency.json` measures the deployed synthetic storefront.

Run `python src/reproduce.py` at repository root for new headline measurements.
Fresh reports are kept separately under `runs/hm-*/report/`.
