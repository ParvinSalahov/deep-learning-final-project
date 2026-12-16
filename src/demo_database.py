"""Write the demo shop to database/seed.sql and load it into Cloudflare D1.

src/build_demo.py runs this after src/demo_data.py and src/prepare_data.py.
"""
from collections.abc import Iterator
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pandas as pd

from prepare_data import Purchases, to_day

DATABASE = Path(__file__).resolve().parents[1] / "database"
SERVED_SPLIT = "test"   # the split whose models the demo serves; its best-sellers become the trending list
STATEMENT_SIZE = 50_000  # characters; D1 refuses statements over 100 KB
LONGEST_PATH = 259       # characters; beyond this the local D1 on Windows stops with "internal error"


# ------------------------------------------------------------- seed.sql

def quote(value) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    return str(int(value))


def insert(table: str, rows: pd.DataFrame, update_on: str | None = None) -> Iterator[str]:
    """INSERT statements for all rows. With `update_on`, rows whose key already exists are updated."""
    ending = ""
    if update_on:
        changes = ", ".join(f"{c} = excluded.{c}" for c in rows.columns if c != update_on)
        ending = f"\nON CONFLICT ({update_on}) DO UPDATE SET {changes}"
    head = f"INSERT INTO {table} ({', '.join(rows.columns)}) VALUES\n"

    lines, size = [], 0
    for row in rows.itertuples(index=False):
        line = f"({', '.join(map(quote, row))})"
        if lines and size + len(line) > STATEMENT_SIZE:
            yield head + ",\n".join(lines) + ending + ";"
            lines, size = [], 0
        lines.append(line)
        size += len(line)
    if lines:
        yield head + ",\n".join(lines) + ending + ";"


def trending(processed_dir: Path, cutoff: int, num_items: int) -> np.ndarray:
    """Every item's rank by sales in the seven days before `cutoff`, 1 for the best-seller.

    Ties go to the lower item number, as they do in the models' trending list.
    """
    purchases = Purchases.load(processed_dir / "purchases.npz")
    sold = np.bincount(purchases.item[purchases.window(cutoff - 7, cutoff)], minlength=num_items + 1)[1:]
    rank = np.empty(num_items, dtype=np.int64)
    rank[np.argsort(-sold, kind="stable")] = np.arange(1, num_items + 1)
    return rank


def catalog_rows(articles: pd.DataFrame, rank: np.ndarray) -> pd.DataFrame:
    """The columns of the products table, under the names the storefront uses."""
    products = articles.rename(columns={
        "article_id": "id", "prod_name": "name", "detail_desc": "description", "product_group_name": "category",
        "product_type_name": "type", "colour_group_name": "color", "section_name": "style",
    })
    products["popularity"] = np.rint(100 * (len(rank) - rank) / (len(rank) - 1)).astype(int)
    products["trending_rank"] = rank
    return products[["id", "name", "description", "price", "category", "type", "shape", "color", "style",
                     "fabric", "launched_on", "popularity", "trending_rank"]]


def seed_statements(shop: dict, contract: dict) -> Iterator[str]:
    """Fills the catalog and the ready-made shoppers. Visitors' own sessions are left alone.

    Running it again is safe: it brings the catalog up to date and resets the ready-made shoppers.
    """
    raw, processed = Path(contract["raw_dir"]), Path(contract["processed_dir"])
    articles = pd.read_csv(raw / "articles.csv")
    rank = trending(processed, to_day(contract["cutoffs"][SERVED_SPLIT]), len(articles))
    products = catalog_rows(articles, rank)
    categories = pd.DataFrame({"name": list(dict.fromkeys(t["category"] for t in shop["types"].values()))})
    categories["position"] = range(1, len(categories) + 1)

    yield from insert("categories", categories, update_on="name")
    yield from insert("products", products, update_on="id")
    yield f"DELETE FROM products WHERE id NOT IN ({', '.join(map(str, products['id']))});"
    yield f"DELETE FROM categories WHERE name NOT IN ({', '.join(map(quote, categories['name']))});"

    names = list(shop["demo_shoppers"])
    sessions = pd.DataFrame({"id": ["demo-" + name.lower().replace(" ", "-") for name in names], "demo_name": names})
    customers = pd.read_csv(raw / "customers.csv", nrows=len(names))["customer_id"]
    session_of = dict(zip(customers, sessions["id"]))

    def demo_rows(file: str, **columns: str) -> pd.DataFrame:
        table = pd.read_csv(raw / f"{file}.csv").rename(columns=columns)
        table.insert(0, "session_id", table["customer_id"].map(session_of))
        return table.dropna(subset="session_id")[["session_id", *columns.values()]]

    favorites = demo_rows("favorites", article_id="product_id", saved_at="created_at")
    history = demo_rows("transactions_train", article_id="product_id", purchased_at="created_at")
    yield "DELETE FROM sessions WHERE demo_name IS NOT NULL;"
    yield from insert("sessions", sessions)
    yield from insert("preferences", demo_rows("preferences", kind="kind", value="value"))
    yield from insert("favorites", favorites.drop_duplicates(["session_id", "product_id"]))
    yield from insert("interactions", history.assign(type="purchase"))


def write_seed(shop: dict, contract: dict, path: Path = DATABASE / "seed.sql") -> None:
    note = "-- Written by src/build_demo.py. Change demo/configs/shop.yaml and run it again instead of editing this file.\n\n"
    text = note + "\n\n".join(seed_statements(shop, contract)) + "\n"
    if not path.exists() or path.read_text(encoding="utf-8") != text:  # rewriting the same text can change its line endings
        path.write_text(text, encoding="utf-8", newline="\n")


# ------------------------------------------------------------------- D1

def local_folder(config: Path) -> Path:
    """Where the local D1 lives: wrangler's usual folder next to `config`, or the home folder if that path is too long."""
    usual = config.parent / ".wrangler" / "state"
    longest = usual / "v3" / "d1" / "miniflare-D1DatabaseObject" / f"{'0' * 64}.sqlite-journal"
    if os.name == "nt" and len(str(longest)) > LONGEST_PATH:
        return Path.home() / ".fashion-demo"
    return usual


class D1:
    """The demo database, reached through Cloudflare's wrangler."""

    def __init__(self, config: Path = DATABASE / "wrangler.jsonc", remote: bool = False):
        self.config = Path(config).resolve()
        self.where = ["--remote"] if remote else ["--local", "--persist-to", str(local_folder(self.config))]
        self.npx = shutil.which("npx")
        if self.npx is None:
            raise SystemExit("Loading D1 needs Node.js (nodejs.org). To build only the data, add --data-only.")

    def wrangler(self, *args: str) -> str:
        command = [self.npx, "--yes", "wrangler@4", "d1", *args, *self.where, "--config", self.config.name]
        result = subprocess.run(command, cwd=self.config.parent, env=os.environ | {"WRANGLER_HIDE_BANNER": "true"},
                                capture_output=True, text=True, encoding="utf-8", stdin=subprocess.DEVNULL)
        if result.returncode:
            raise SystemExit(f"wrangler d1 {args[0]} failed:\n{result.stdout}\n{result.stderr}")
        return result.stdout

    def load(self, seed: Path = DATABASE / "seed.sql") -> None:
        self.wrangler("migrations", "apply", "DB")
        self.wrangler("execute", "DB", "--yes", "--file", str(seed))

    def query(self, sql: str) -> list[dict]:
        output = self.wrangler("execute", "DB", "--json", "--command", sql)
        return json.loads(output[output.index("["):])[0]["results"]


def check_ids(database, contract: dict) -> int:
    """Stops unless the database and the models use the same products and the same trending list."""
    processed = Path(contract["processed_dir"])
    model_ids = np.load(processed / "idx_to_article.npy")[1:]
    stored = [row["id"] for row in database.query("SELECT id FROM products ORDER BY id")]
    if stored != model_ids.tolist():
        raise SystemExit(f"The database holds {len(stored):,} products and the models know {len(model_ids):,}, or their IDs differ.")

    best = np.load(processed / SERVED_SPLIT / "popularity_top200.npy")[:12]
    trending_now = [row["id"] for row in database.query("SELECT id FROM products ORDER BY trending_rank LIMIT 12")]
    if trending_now != model_ids[best - 1].tolist():
        raise SystemExit("The database's trending list differs from the models' list.")
    return len(stored)
