"""Build the demo shop's data and load it into Cloudflare D1, all in one command:

    python src/build_demo.py               # data, splits, database/seed.sql and a D1 on this computer
    python src/build_demo.py --data-only   # the same without D1, so it needs no Node.js
    python src/build_demo.py --remote      # fill the D1 on Cloudflare instead

docs/part1_demo.md lists what this writes and how the other parts use it.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from demo_data import load_shop, make_shop, write_shop
from demo_database import DATABASE, D1, check_ids, local_folder, write_seed
from prepare_data import METADATA, check_fingerprints, load_contract, prepare

DEMO = Path(__file__).resolve().parents[1] / "demo"
PICKS = 5  # slots per shopper: up to two styles and three colors


def save_style_picks(contract: dict) -> None:
    """Saves the styles and colors each shopper picked, in the form the preference encoder reads.

    picks[shopper, slot] has one code per metadata field, all 0 except for the picked one.
    Unused slots are all 0. Shoppers are in customers.csv order, as in purchases.npz.
    """
    raw, processed = Path(contract["raw_dir"]), Path(contract["processed_dir"])
    customers = pd.Index(pd.read_csv(raw / "customers.csv", usecols=["customer_id"])["customer_id"])
    labels = json.loads((processed / "item_features.json").read_text(encoding="utf-8"))
    chosen = pd.read_csv(raw / "preferences.csv")

    field = chosen["kind"].map(contract["site_fields"])
    code = [labels[f].index(value) for f, value in zip(field, chosen["value"])]
    slot = chosen.groupby("customer_id").cumcount()
    picks = np.zeros((len(customers), PICKS, len(METADATA)), dtype=np.int16)
    picks[customers.get_indexer(chosen["customer_id"]), slot, field.map(list(METADATA).index)] = code
    np.save(processed / "style_picks.npy", picks)


def build_data(shop: dict, contract: dict) -> dict:
    """Writes every data file. Returns fingerprints that show whether two computers got the same data."""
    raw = Path(contract["raw_dir"])
    write_shop(make_shop(shop), raw)
    found = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()[:16] for path in sorted(raw.glob("*.csv"))}
    found.update(prepare(contract))
    save_style_picks(contract)
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the demo data and load it into D1.")
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--data-only", action="store_true", help="do not touch D1")
    where.add_argument("--remote", action="store_true", help="fill the D1 on Cloudflare, not the local one")
    parser.add_argument("--config", type=Path, default=DATABASE / "wrangler.jsonc", help="wrangler config that has the DB binding")
    parser.add_argument("--update-fingerprints", action="store_true", help="accept the data after changing demo/configs")
    args = parser.parse_args()
    config = args.config.resolve()

    os.chdir(DEMO)  # the same layout as the project root, so nothing here touches the H&M files
    shop, contract = load_shop(), load_contract()
    print("Inventing the shop...")
    check_fingerprints(build_data(shop, contract), args.update_fingerprints)
    write_seed(shop, contract)
    print(f"Wrote {DATABASE.name}/seed.sql")
    if args.data_only:
        return

    print(f"Loading the {'Cloudflare' if args.remote else 'local'} D1 database...")
    database = D1(config, args.remote)
    database.load()
    print(f"Done. D1 and the models share the same {check_ids(database, contract):,} products.")
    folder = local_folder(config)
    if not args.remote and not folder.is_relative_to(config.parent):
        print(f"The path to {config.parent.name}/ is too long for a local D1 on Windows, so the database is in {folder}.\n"
              f'Add this to your own wrangler commands: --persist-to "{folder}"')


if __name__ == "__main__":
    main()
