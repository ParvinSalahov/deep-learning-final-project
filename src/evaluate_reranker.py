"""Compare popularity, retrieval, and the saved reranker on the held-out split."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from metrics import average, score_shoppers
from prepare_data import load_contract
from prepare_reranker_data import build_reranker_features
from reranker import load_reranker, rank_with_model, top_items


def ranking_metrics(per_shopper, who=None):
    if who is not None and not who.any():
        return None
    result = average(per_shopper, who)
    return {name: result[name] for name in ("ndcg@12", "map@12")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/reranker/reranker.pt"))
    parser.add_argument("--output", type=Path, default=Path("report/part3_reranker_test.json"))
    args = parser.parse_args()
    device = torch.device("cpu")
    torch.set_num_threads(1)

    contract = load_contract()
    processed = Path(contract["processed_dir"]) / "test"
    candidate_file = Path("runs/retrieval/test/hybrid/test_top200_candidates.npz")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = load_reranker(args.checkpoint, device)

    features, labels, valid = build_reranker_features("test")
    with np.load(candidate_file) as candidates, np.load(processed / "test_data.npz") as data:
        items = candidates["candidate_indices"]
        target_row = data["target_row"]
        target_item = data["target_item"]

    if not (np.bincount(target_row, minlength=len(items)) > 0).all():
        raise ValueError("Expected held-out purchases for every test shopper")

    popular = np.load(processed / "popularity_top200.npy")[:12]
    ranked_lists = {
        "recent_popularity": np.broadcast_to(popular, (len(items), len(popular))),
        "retrieval_only": top_items(items, features[:, :, 0], valid),
        "retrieval_plus_reranking": rank_with_model(model, items, features, valid, device),
    }
    no_hit = ~(labels & valid).any(axis=1)
    results = {}
    for name, ranked in ranked_lists.items():
        per_shopper = score_shoppers(ranked, target_row, target_item)
        results[name] = {
            "all_shoppers": ranking_metrics(per_shopper),
            "no_retrieved_purchase": ranking_metrics(per_shopper, no_hit),
        }

    report = {
        "split": "test",
        "cutoff": str(contract["cutoffs"]["test"]),
        "checkpoint": args.checkpoint.as_posix(),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "epoch_selected_on_validation": int(checkpoint["epoch"]),
        "candidates": candidate_file.as_posix(),
        "shoppers": len(items),
        "shoppers_with_no_retrieved_purchase": int(no_hit.sum()),
        "metrics": results,
    }
    formatted = json.dumps(report, indent=2) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(formatted, encoding="utf-8")
    print(formatted, end="")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
