"""Compare the metadata, item-ID and hybrid towers in the same retrieval setup.

    python src/compare_item_towers.py

Two experiments, each repeated with three random seeds:
  1. Recommend items for the test week.
  2. Hide 10% of products from training, then try to recommend them. This imitates new
     arrivals, except that we know who really bought them.

Writes report/part1_results.json.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from metrics import average, score_shoppers
from prepare_data import Histories, Purchases, shopper_features, to_day, training_examples, week_examples
from train_item_tower import load_rows, load_settings, recommend, train_towers

TOWERS = ("id", "metadata", "hybrid")
WITHHELD_SHARE = 0.10


def pick_withheld(index_to_article: np.ndarray, share: float = WITHHELD_SHARE, seed: int = 0) -> np.ndarray:
    """Every color of a random share of products, as item indices.

    Hiding single articles would be too easy: a tower could learn a hidden item from the
    same product in another color.
    """
    product = index_to_article // 1000  # article_id = product code + three digits for the color
    products = np.unique(product[1:])
    chosen = np.random.default_rng(seed).choice(products, round(len(products) * share), replace=False)
    return np.flatnonzero(np.isin(product, chosen))


def predict_week(split: str, settings: dict, num_items: int) -> dict:
    """Experiment 1. Returns training rows and a function that scores one pair of trained towers."""
    processed = Path(settings["contract"]["processed_dir"])
    purchases, cutoff = Purchases.load(processed / "purchases.npz"), to_day(settings["contract"]["cutoffs"][split])
    sold_before = np.unique(purchases.item[purchases.window(0, cutoff)])
    on_sale = np.load(processed / split / "on_sale.npy")
    rows = load_rows(settings, split, "test")
    has_history = rows["seq_lengths"] > 0
    is_new = ~np.isin(rows["target_item"], sold_before)

    def score(towers) -> dict:
        found = recommend(*towers, rows, num_items)
        found_on_sale = recommend(*towers, rows, num_items, only=on_sale)
        scores = score_shoppers(found, rows["target_row"], rows["target_item"])
        return {
            "all shoppers": average(scores),
            "all shoppers, skipping discontinued items": average(
                score_shoppers(found_on_sale, rows["target_row"], rows["target_item"])
            ),
            "shoppers with history": average(scores, has_history),
            "new shoppers": average(scores, ~has_history),
            "purchases of items first sold this week": average(
                score_shoppers(found, rows["target_row"][is_new], rows["target_item"][is_new])
            ),
        }

    return {"train": load_rows(settings, split, "train"), "score": score}


def withheld_items(split: str, settings: dict, num_items: int) -> dict:
    """Experiment 2. Hidden items are removed from training targets and from every history."""
    contract = settings["contract"]
    processed, cutoff = Path(contract["processed_dir"]), to_day(contract["cutoffs"][split])
    hidden = pick_withheld(np.load(processed / "idx_to_article.npy"))
    purchases, customers = Purchases.load(processed / "purchases.npz"), np.load(processed / "customers.npz")

    visible = purchases.without_items(hidden)
    histories = Histories(visible, len(customers["age_norm"]))
    train = training_examples(visible, histories, cutoff, contract["train_weeks"], contract["max_seq_len"])
    rows = week_examples(purchases, histories, cutoff, contract["max_seq_len"])
    for r in (train, rows):
        r.update(shopper_features(r, customers))

    wanted = np.isin(rows["target_item"], hidden)
    target_row, target_item = rows["target_row"][wanted], rows["target_item"][wanted]
    print(f"Withheld {len(hidden):,} items; {len(np.unique(target_row)):,} shoppers bought one that week ({wanted.sum():,} purchases)")

    def score(towers) -> dict:
        return {
            "searching all items": average(score_shoppers(recommend(*towers, rows, num_items), target_row, target_item)),
            "searching only withheld items": average(
                score_shoppers(recommend(*towers, rows, num_items, only=hidden), target_row, target_item)
            ),
        }

    return {"train": train, "score": score}


def summarize(runs: list[dict]) -> dict:
    """Mean and standard deviation of every score over the seeds."""
    summary: dict = {}
    for group in runs[0]:
        for name in runs[0][group]:
            values = [run[group][name] for run in runs]
            summary.setdefault(group, {})[name] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare item towers.")
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--experiment", choices=["week", "withheld"], help="run only one of the two")
    args = parser.parse_args()

    settings = load_settings()
    num_items = settings["num_items"]
    out = Path("report/part1_results.json")
    results = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}

    for name, experiment in (("week", predict_week), ("withheld", withheld_items)):
        if args.experiment not in (None, name):
            continue
        setup = experiment(args.split, settings, num_items)
        for tower in TOWERS:
            start, runs = time.perf_counter(), []
            for seed in range(args.seeds):
                towers = train_towers(tower, setup["train"], settings, seed, verbose=False)
                runs.append(setup["score"](towers))
            summary = summarize(runs)
            results.setdefault(args.split, {}).setdefault(name, {})[tower] = summary
            out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

            print(f"{name}: {tower} tower ({time.perf_counter() - start:.0f}s for {args.seeds} seeds)")
            for group, scores in summary.items():
                line = "  ".join(f"{s} {v['mean']:.4f} (sd {v['std']:.4f})" for s, v in scores.items())
                print(f"  {group:42s} {line}", flush=True)
        del setup


if __name__ == "__main__":
    main()
