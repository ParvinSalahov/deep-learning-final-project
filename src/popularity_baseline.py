"""Score the recent-popularity baseline: everyone is shown the same best-sellers.

    python src/popularity_baseline.py

Writes report/part1_baseline.json.
"""
import json
from pathlib import Path

import numpy as np

from metrics import average, score_shoppers
from prepare_data import Purchases, load_contract, popular_items, to_day

LOOKBACK_DAYS = (3, 7, 14, 28)


def main() -> None:
    contract = load_contract()
    processed = Path(contract["processed_dir"])
    purchases = Purchases.load(processed / "purchases.npz")

    results: dict = {}
    for split in ("validation", "test"):
        rows = np.load(processed / split / "test_data.npz")
        has_history = rows["seq_lengths"] > 0
        results[split] = {}
        for days in LOOKBACK_DAYS:
            top = popular_items(purchases, to_day(contract["cutoffs"][split]), days)
            everyone = np.broadcast_to(top, (len(has_history), len(top)))
            scores = score_shoppers(everyone, rows["target_row"], rows["target_item"])
            results[split][f"{days} days"] = {
                "all shoppers": average(scores),
                "with history": average(scores, has_history),
                "new shoppers": average(scores, ~has_history),
            }

    # The lookback is picked on validation, so the test week plays no part in the choice.
    best = max(results["validation"], key=lambda d: results["validation"][d]["all shoppers"]["recall@200"])
    results["best lookback (chosen on validation)"] = best

    Path("report/part1_baseline.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for split in ("validation", "test"):
        print(f"\n{split}: popularity baseline, all shoppers")
        for lookback, groups in results[split].items():
            line = "  ".join(f"{name} {value:.4f}" for name, value in groups["all shoppers"].items())
            print(f"  last {lookback:8s} {line}{'   <- best on validation' if lookback == best else ''}")


if __name__ == "__main__":
    main()
