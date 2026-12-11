"""Train the Part 3 reranker and select its checkpoint on the validation split."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from metrics import average, score_shoppers
from prepare_data import load_contract
from prepare_reranker_data import build_reranker_features


class Reranker(nn.Module):
    def __init__(self, mean, scale):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))
        self.network = nn.Sequential(nn.Linear(3, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, features):
        return self.network((features - self.mean) / self.scale).squeeze(-1)


def make_training_data(features, labels, valid, rng):
    positive = np.flatnonzero(labels & valid)
    negative = np.flatnonzero(~labels & valid)
    if not len(positive) or not len(negative):
        raise ValueError("Reranker training requires both positive and negative candidates")

    # Keep every positive and sample up to ten negatives per positive.
    negative = rng.choice(negative, size=min(len(negative), 10 * len(positive)), replace=False)
    selected = np.concatenate((positive, negative))
    inputs = features.reshape(-1, features.shape[-1])[selected]
    targets = labels.ravel()[selected].astype(np.float32)
    return inputs, targets


def top_items(items, scores, valid):
    order = np.argsort(-np.where(valid, scores, -np.inf), axis=1, kind="stable")[:, :12]
    ranked = np.take_along_axis(items, order, axis=1)
    return np.where(np.take_along_axis(valid, order, axis=1), ranked, 0)


@torch.inference_mode()
def rank_with_model(model, items, features, valid, device):
    model.eval()
    ranked = []
    for start in range(0, len(items), 256):
        batch = slice(start, start + 256)
        scores = model(torch.from_numpy(features[batch]).to(device)).cpu().numpy()
        ranked.append(top_items(items[batch], scores, valid[batch]))
    return np.concatenate(ranked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}", flush=True)

    train_features, train_labels, train_valid = build_reranker_features("rerank_train")
    inputs, targets = make_training_data(train_features, train_labels, train_valid, rng)
    del train_features, train_labels, train_valid
    print(f"Training pairs: {len(targets):,} ({int(targets.sum()):,} positive)", flush=True)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(inputs), torch.from_numpy(targets)),
        batch_size=args.batch_size,
        shuffle=True,
    )
    model = Reranker(inputs.mean(axis=0), np.maximum(inputs.std(axis=0), 1e-6)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()

    val_features, _, val_valid = build_reranker_features("validation")
    with np.load("runs/retrieval/validation/hybrid/validation_top200_candidates.npz") as candidates:
        val_items = candidates["candidate_indices"]
    processed = Path(load_contract()["processed_dir"])
    with np.load(processed / "validation" / "test_data.npz") as validation:
        target_row = validation["target_row"]
        target_item = validation["target_item"]

    baseline = top_items(val_items, val_features[:, :, 0], val_valid)
    baseline_metrics = average(score_shoppers(baseline, target_row, target_item))
    print(f"Validation retrieval-only: {baseline_metrics}", flush=True)

    output = Path("runs/reranker/reranker.pt")
    output.parent.mkdir(parents=True, exist_ok=True)
    best_ndcg = -np.inf
    for epoch in range(1, args.epochs + 1):
        started = perf_counter()
        model.train()
        total_loss = 0.0
        for features, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(features.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)

        ranked = rank_with_model(model, val_items, val_features, val_valid, device)
        scores = average(score_shoppers(ranked, target_row, target_item))
        print(
            f"Epoch {epoch}/{args.epochs} | loss {total_loss / len(targets):.4f} | "
            f"NDCG@12 {scores['ndcg@12']:.5f} | MAP@12 {scores['map@12']:.5f} | "
            f"{perf_counter() - started:.1f}s",
            flush=True,
        )
        if scores["ndcg@12"] > best_ndcg:
            best_ndcg = scores["ndcg@12"]
            torch.save({"model_state": model.state_dict(), "epoch": epoch, "validation": scores}, output)
    print(f"Best checkpoint: {output}")


if __name__ == "__main__":
    main()
