"""Train a cold-start encoder from simulated pre-cutoff onboarding examples."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from preference_encoder import PreferenceEncoder, contrastive_loss
from prepare_data import METADATA, Purchases, load_contract, to_day
from model_loading import checkpoint_sha256, load_retrieval_models


def build_onboarding_pairs(
    purchases: Purchases,
    cutoff: int,
    item_features: np.ndarray,
    max_favorites: int = 5,
    max_examples_per_shopper: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Make favorite seeds and later targets using purchases strictly before cutoff."""
    if max_favorites < 1 or max_examples_per_shopper < 1:
        raise ValueError("favorite and example limits must be positive")
    if (np.diff(purchases.day) < 0).any():
        raise ValueError("purchases must be sorted by day")

    before_cutoff = purchases.window(0, cutoff)
    days = purchases.day[before_cutoff]
    customers = purchases.customer[before_cutoff]
    items = purchases.item[before_cutoff]
    if len(days) and not (days < cutoff).all():
        raise AssertionError("onboarding data includes purchases on or after the cutoff")

    order = np.lexsort((days, customers))
    customers, items = customers[order], items[order]
    starts = np.r_[0, np.flatnonzero(np.diff(customers)) + 1]
    ends = np.r_[starts[1:], len(customers)]
    seed_rows: list[np.ndarray] = []
    targets: list[int] = []

    for start, end in zip(starts, ends):
        seen: set[int] = set()
        unique_items: list[int] = []
        for item in items[start:end]:
            item_id = int(item)
            if item_id not in seen:
                seen.add(item_id)
                unique_items.append(item_id)
        if len(unique_items) < 2:
            continue

        first_target = max(1, len(unique_items) - max_examples_per_shopper)
        for target_position in range(first_target, len(unique_items)):
            seeds = unique_items[max(0, target_position - max_favorites):target_position]
            row = np.zeros(max_favorites, dtype=np.int32)
            row[-len(seeds):] = seeds
            seed_rows.append(row)
            targets.append(unique_items[target_position])

    if not seed_rows:
        raise ValueError("No onboarding examples with both prior favorites and targets")
    seeds_array = np.stack(seed_rows)
    targets_array = np.asarray(targets, dtype=np.int32)
    if seeds_array.max() >= len(item_features) or targets_array.max() >= len(item_features):
        raise ValueError("Purchases contain item indices missing from item_features")
    return seeds_array, targets_array


def train_encoder(
    item_tower: torch.nn.Module,
    model: PreferenceEncoder,
    seed_items: np.ndarray,
    target_items: np.ndarray,
    item_features: np.ndarray,
    epochs: int,
    batch_size: int,
    temperature: float,
    lr: float,
    seed: int,
    device: torch.device,
) -> None:
    """Train only the preference encoder; the supplied item tower stays frozen."""
    if epochs < 1 or batch_size < 1 or lr <= 0 or temperature <= 0:
        raise ValueError("epochs, batch_size, lr, and temperature must be positive")
    if len(seed_items) != len(target_items):
        raise ValueError("seed_items and target_items must have the same number of rows")

    item_tower.eval()
    for parameter in item_tower.parameters():
        parameter.requires_grad_(False)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    style_features = item_features[:, :len(METADATA)]

    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        order = rng.permutation(len(target_items))
        total_loss = 0.0
        model.train()
        for indices in np.array_split(order, max(1, int(np.ceil(len(order) / batch_size)))):
            if not len(indices):
                continue
            seed_batch = seed_items[indices]
            target_batch = target_items[indices]
            style_codes = style_features[seed_batch]
            seed_tensor = torch.as_tensor(seed_batch, dtype=torch.long, device=device)
            target_tensor = torch.as_tensor(target_batch, dtype=torch.long, device=device)

            with torch.no_grad():
                favorite_vectors = item_tower(seed_tensor)
                target_vectors = item_tower(target_tensor)

            style_tensor = torch.as_tensor(style_codes, dtype=torch.long, device=device)
            favorite_mask = seed_tensor > 0
            style_mask = style_tensor.ne(0).any(dim=-1)
            modes = torch.randint(0, 3, (len(indices),), device=device)
            style_mask &= (modes != 1)[:, None]
            favorite_mask &= (modes != 0)[:, None]

            optimizer.zero_grad(set_to_none=True)
            shopper_vectors = model(
                style_tensor,
                favorite_vectors,
                style_mask=style_mask,
                favorite_mask=favorite_mask,
            )
            loss = contrastive_loss(shopper_vectors, target_vectors, target_tensor, temperature)
            loss.backward()
            optimizer.step()
            total_loss += loss.detach().item() * len(indices)

        print(
            f"Epoch {epoch}/{epochs} | loss {total_loss / len(target_items):.4f} | "
            f"{time.perf_counter() - started:.1f}s",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["rerank_train", "validation", "test"], default="rerank_train")
    parser.add_argument("--tower", choices=["metadata", "hybrid"], default="hybrid")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--max-favorites", type=int, default=5)
    parser.add_argument("--max-examples-per-shopper", type=int, default=5)
    parser.add_argument("--field-dim", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.field_dim < 1 or args.hidden_dim < 1:
        parser.error("--epochs, --batch-size, --field-dim, and --hidden-dim must be positive")
    if args.temperature <= 0 or args.lr <= 0:
        parser.error("--temperature and --lr must be positive")

    contract = load_contract()
    split = args.split
    cutoff = to_day(contract["cutoffs"][split])
    processed = Path(contract["processed_dir"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    retrieval_dir = Path("runs/retrieval") / split / args.tower
    retrieval_path = retrieval_dir / "two_tower_checkpoint.pt"
    retrieval_sha256 = checkpoint_sha256(retrieval_path)
    print(f"Loading frozen {args.tower} tower from {retrieval_path} (SHA-256 {retrieval_sha256})", flush=True)
    item_tower, _, _ = load_retrieval_models(
        retrieval_path,
        processed,
        device,
        expected_split=split,
        expected_tower_kind=args.tower,
    )
    item_features = np.load(processed / "item_features.npy")
    purchases = Purchases.load(processed / "purchases.npz")
    seed_items, target_items = build_onboarding_pairs(
        purchases, cutoff, item_features, args.max_favorites, args.max_examples_per_shopper
    )
    print(
        f"Split {split} cutoff {contract['cutoffs'][split]} | "
        f"{len(target_items):,} pre-cutoff onboarding pairs | device {device}",
        flush=True,
    )

    fields = len(METADATA)
    field_sizes = (item_features[:, :fields].max(axis=0) + 1).tolist()
    model = PreferenceEncoder(
        field_sizes=field_sizes,
        embed_dim=contract["embed_dim"],
        field_dim=args.field_dim,
        hidden_dim=args.hidden_dim,
    )
    train_encoder(
        item_tower, model, seed_items, target_items, item_features,
        epochs=args.epochs,
        batch_size=args.batch_size,
        temperature=args.temperature,
        lr=args.lr,
        seed=args.seed,
        device=device,
    )

    output = args.output or Path("runs/preference_encoder") / split / "preference_encoder.pt"
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.cpu().state_dict(),
            "field_sizes": field_sizes,
            "embed_dim": contract["embed_dim"],
            "field_dim": args.field_dim,
            "hidden_dim": args.hidden_dim,
            "split": split,
            "cutoff": contract["cutoffs"][split],
            "tower_kind": args.tower,
            "retrieval_sha256": retrieval_sha256,
            "training_pairs": len(target_items),
            "training_settings": {
                key: value for key, value in vars(args).items()
                if key not in ("output", "split", "tower")
            },
        },
        output,
    )
    print(f"Saved preference encoder to {output}")


if __name__ == "__main__":
    main()
