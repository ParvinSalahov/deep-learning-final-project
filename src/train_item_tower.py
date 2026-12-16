"""Train an item tower together with Parvin's shopper tower.

    python src/train_item_tower.py --tower hybrid --split test

The two towers must come from the same run, or their vectors are not comparable. This saves
both to runs/item_tower/<split>/<tower>/, along with a vector for every item.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from item_tower import build_item_tower
from metrics import average, score_shoppers
from prepare_data import FINGERPRINTS, load_contract
from retrieval import FaissRetriever
from shopper_tower import ShopperTower
from train import encode_all_shoppers

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_settings() -> dict:
    """Part 1's settings, plus the shopper tower's settings from Parvin's config."""
    settings = yaml.safe_load(Path("configs/item_config.yaml").read_text(encoding="utf-8"))
    theirs = yaml.safe_load(Path("configs/shopper_config.yaml").read_text(encoding="utf-8"))
    contract = load_contract()
    mapping = json.loads((Path(contract["processed_dir"]) / "article_mapping.json").read_text(encoding="utf-8"))
    return {**settings, "shopper_tower": theirs["model"], "contract": contract, "num_items": mapping["num_items"]}


def load_rows(settings: dict, split: str, name: str) -> dict:
    """name: "train" for the training weeks, "test" for the week being predicted."""
    with np.load(Path(settings["contract"]["processed_dir"]) / split / f"{name}_data.npz") as f:
        return {key: f[key] for key in f.files if key != "customer_ids"}


def build_towers(kind: str, settings: dict) -> tuple[torch.nn.Module, ShopperTower]:
    contract = settings["contract"]
    item_tower = build_item_tower(kind, contract["processed_dir"], contract["embed_dim"], **settings["item_tower"])
    shopper_options = {
        key: settings["shopper_tower"][key]
        for key in ("embed_dim", "hidden_dim", "dropout", "pooling")
    }
    return item_tower.to(DEVICE), ShopperTower(**shopper_options).to(DEVICE)


def train_towers(kind: str, rows: dict, settings: dict, seed: int = 0, verbose: bool = True):
    """Returns (item_tower, shopper_tower) trained on `rows`.

    Each shopper in a batch learns to score the item they bought above the items bought by
    the other shoppers in the batch.
    """
    torch.manual_seed(seed)
    item_tower, shopper_tower = build_towers(kind, settings)
    options = settings["training"]
    epochs, batch_size = options["epochs"][kind], options["batch_size"]

    history = torch.as_tensor(rows["seq_matrix"], device=DEVICE)
    age = torch.as_tensor(rows["age_norm"], device=DEVICE)
    status = torch.as_tensor(rows["status_idx"], device=DEVICE)
    pair_row = torch.as_tensor(rows["target_row"], device=DEVICE).long()
    pair_item = torch.as_tensor(rows["target_item"], device=DEVICE).long()

    # Best-sellers show up as the wrong answer far more often than other items, which would
    # teach the model to avoid them. Subtracting the log of each item's share cancels that out.
    share = torch.bincount(pair_item) / len(pair_item)
    log_share = share.clamp(min=1e-12).log()

    parameters = [*item_tower.parameters(), *shopper_tower.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=options["lr"], weight_decay=1e-4)

    for epoch in range(1, epochs + 1):
        item_tower.train()
        shopper_tower.train()
        start, total = time.perf_counter(), 0.0
        for batch in torch.randperm(len(pair_row), device=DEVICE).split(batch_size):
            row, item = pair_row[batch], pair_item[batch]
            seen = history[row].long()
            shopper = shopper_tower(item_tower(seen), seen != 0, age[row], status[row])
            logits = shopper @ item_tower(item).T / options["temperature"] - log_share[item]

            # An item this shopper also bought is not a wrong answer.
            also_right = (item[:, None] == item) | (row[:, None] == row)
            also_right.fill_diagonal_(False)
            logits = logits.masked_fill(also_right, float("-inf"))

            loss = F.cross_entropy(logits, torch.arange(len(batch), device=DEVICE))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(batch)
        if verbose:
            print(f"  epoch {epoch}/{epochs}  loss {total / len(pair_row):.3f}  {time.perf_counter() - start:.0f}s", flush=True)
    return item_tower.eval(), shopper_tower.eval()


@torch.no_grad()
def item_vectors(item_tower: torch.nn.Module, num_items: int) -> np.ndarray:
    """Every item's vector, with item i in row i."""
    item_tower.eval()
    return item_tower(torch.arange(num_items + 1, device=DEVICE)).cpu().numpy()


def recommend(item_tower, shopper_tower, rows: dict, num_items: int, k: int = 200, only: np.ndarray | None = None) -> np.ndarray:
    """The k best items for each shopper, found with Parvin's exact FAISS search.

    `only` limits the search to some items.
    """
    candidates = np.arange(num_items + 1) if only is None else np.concatenate([[0], only])
    index = FaissRetriever(shopper_tower.embed_dim, "flat")
    index.build(item_vectors(item_tower, num_items)[candidates])
    shoppers = encode_all_shoppers(shopper_tower, item_tower, rows["seq_matrix"], rows["age_norm"], rows["status_idx"], DEVICE)
    _, found, _ = index.search(shoppers, min(k, len(candidates)))
    return candidates[found]


def save_towers(folder: Path, kind: str, split: str, item_tower, shopper_tower, num_items: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "item_tower": item_tower.state_dict(),
            "shopper_tower": shopper_tower.state_dict(),
            "kind": kind,
            "split": split,
            "data_fingerprints": json.loads(FINGERPRINTS.read_text(encoding="utf-8")),
        },
        folder / "towers.pt",
    )
    np.save(folder / "item_embeddings.npy", item_vectors(item_tower, num_items))


def load_towers(folder: Path, settings: dict):
    """Loads what save_towers wrote. Refuses towers that were trained on different data."""
    saved = torch.load(folder / "towers.pt", map_location=DEVICE)
    if saved["data_fingerprints"] != json.loads(FINGERPRINTS.read_text(encoding="utf-8")):
        raise ValueError(f"{folder} was trained on a different version of the data. Train it again.")
    item_tower, shopper_tower = build_towers(saved["kind"], settings)
    item_tower.load_state_dict(saved["item_tower"])
    shopper_tower.load_state_dict(saved["shopper_tower"])
    return item_tower.eval(), shopper_tower.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an item tower with Parvin's shopper tower.")
    parser.add_argument("--tower", choices=["metadata", "id", "hybrid"], default="hybrid")
    parser.add_argument("--split", choices=["rerank_train", "validation", "test"], default="validation")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    settings = load_settings()
    num_items = settings["num_items"]
    print(f"Training the {args.tower} tower for the {args.split} split on {DEVICE}")
    towers = train_towers(args.tower, load_rows(settings, args.split, "train"), settings, args.seed)

    folder = Path("runs/item_tower") / args.split / args.tower
    save_towers(folder, args.tower, args.split, *towers, num_items)
    print(f"Saved to {folder}")

    rows = load_rows(settings, args.split, "test")
    found = recommend(*towers, rows, num_items)
    scores = average(score_shoppers(found, rows["target_row"], rows["target_item"]))
    print("  ".join(f"{name} {value:.4f}" for name, value in scores.items()))


if __name__ == "__main__":
    main()
