"""Turn the raw H&M files into the data splits that all four parts share.

Run from the project root:

    python src/prepare_data.py

docs/part1.md lists the files this writes.
"""
import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

FIRST_DAY = np.datetime64("2018-09-20")  # the data starts here; dates are stored as days since
FINGERPRINTS = Path("configs/data_fingerprints.json")

# Metadata the item tower reads: column in articles.csv -> column with its readable name.
METADATA = {
    "product_type_no": "product_type_name",
    "product_group_name": "product_group_name",
    "garment_group_no": "garment_group_name",
    "graphical_appearance_no": "graphical_appearance_name",
    "colour_group_code": "colour_group_name",
    "perceived_colour_value_id": "perceived_colour_value_name",
    "perceived_colour_master_id": "perceived_colour_master_name",
    "department_no": "department_name",
    "section_no": "section_name",
    "index_code": "index_name",
    "index_group_no": "index_group_name",
}
PRODUCT_AGE_GROUPS = 64
TEXT_SIZE = 64


def load_contract(path: str = "configs/contract.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def to_day(date: str) -> int:
    """'2020-09-16' -> days since FIRST_DAY."""
    return int((np.datetime64(date) - FIRST_DAY).astype(int))


# ---------------------------------------------------------------- items

def load_articles(raw_dir: Path) -> pd.DataFrame:
    """The catalog in item-index order: row 0 is item 1, row 1 is item 2, and so on."""
    articles = pd.read_csv(raw_dir / "articles.csv", dtype={"article_id": np.int64})
    return articles.sort_values("article_id", ignore_index=True)


def encode_metadata(articles: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """Returns a code for every item and field, plus what each code means.

    codes[item, field] is 0 for the padding item and 1..C for real products.
    """
    codes = np.zeros((len(articles) + 1, len(METADATA) + 1), dtype=np.int16)
    labels = {}
    for j, (column, name_column) in enumerate(METADATA.items()):
        category = pd.Categorical(articles[column])
        codes[1:, j] = category.codes + 1
        names = articles.drop_duplicates(column).set_index(column, drop=False)[name_column]
        labels[column] = ["<pad>"] + [str(names[c]) for c in category.categories]

    # H&M numbers products in roughly the order they are released, so the product
    # number says how new an item is, even one that has never been sold.
    rank = articles["product_code"].rank(method="dense").to_numpy() - 1
    group = (rank * PRODUCT_AGE_GROUPS // (rank.max() + 1)).astype(np.int16)
    codes[1:, -1] = group + 1
    labels["product_age"] = ["<pad>"] + [f"age group {g} (0 = oldest)" for g in range(PRODUCT_AGE_GROUPS)]
    return codes, labels


def encode_text(articles: pd.DataFrame) -> np.ndarray:
    """Sums up each item's name and description in TEXT_SIZE numbers. Row 0 is padding.

    TF-IDF scores the words that set an item apart from the rest of the catalog, and SVD
    squeezes those thousands of word scores into a short vector.
    """
    text = articles["prod_name"].fillna("") + " " + articles["detail_desc"].fillna("")
    word_scores = TfidfVectorizer(min_df=5, sublinear_tf=True, stop_words="english").fit_transform(text)
    vectors = TruncatedSVD(TEXT_SIZE, random_state=0).fit_transform(word_scores)
    vectors = (vectors - vectors.mean(axis=0)) / vectors.std(axis=0)
    return np.vstack([np.zeros(TEXT_SIZE), vectors]).astype(np.float32)


# ------------------------------------------------------------ purchases

@dataclass
class Purchases:
    """Every purchase, oldest first, stored as small integers to save memory."""

    day: np.ndarray       # days since FIRST_DAY
    customer: np.ndarray  # row number in customers.csv
    item: np.ndarray      # item index, 1..N

    def window(self, start: int, end: int) -> slice:
        """The purchases made on days start..end-1."""
        return slice(*np.searchsorted(self.day, [start, end]))

    def without_items(self, items: np.ndarray) -> "Purchases":
        drop = np.zeros(max(self.item.max(), items.max()) + 1, dtype=bool)
        drop[items] = True
        keep = ~drop[self.item]
        return Purchases(self.day[keep], self.customer[keep], self.item[keep])

    @classmethod
    def load(cls, path: Path) -> "Purchases":
        with np.load(path) as f:
            return cls(f["day"], f["customer"], f["item"])


def read_purchases(raw_dir: Path, article_ids: np.ndarray, customer_ids: pd.Index) -> Purchases:
    """Reads the 3.5 GB transactions file in chunks, so it needs under 1 GB of memory."""
    days, customers, items = [], [], []
    chunks = pd.read_csv(
        raw_dir / "transactions_train.csv",
        usecols=["t_dat", "customer_id", "article_id"],
        dtype={"article_id": np.int64},
        chunksize=1_000_000,
    )
    for chunk in chunks:
        date = pd.to_datetime(chunk["t_dat"], format="%Y-%m-%d").to_numpy().astype("datetime64[D]")
        item = np.searchsorted(article_ids, chunk["article_id"])
        customer = customer_ids.get_indexer(chunk["customer_id"])
        known = np.take(article_ids, item, mode="clip") == chunk["article_id"].to_numpy()
        if not known.all() or (customer < 0).any():
            raise ValueError("transactions_train.csv mentions an article or customer missing from the other files")
        days.append((date - FIRST_DAY).astype(np.int16))
        customers.append(customer.astype(np.int32))
        items.append((item + 1).astype(np.int32))

    day, customer, item = map(np.concatenate, (days, customers, items))
    if (np.diff(day) < 0).any():  # the Kaggle file is already in date order
        order = np.argsort(day, kind="stable")
        day, customer, item = day[order], customer[order], item[order]
    return Purchases(day, customer, item)


class Histories:
    """Finds each shopper's most recent purchases before any given day."""

    def __init__(self, purchases: Purchases, num_customers: int):
        self.purchases = purchases
        by_customer = np.argsort(purchases.customer, kind="stable")  # oldest first within each shopper
        self.items = purchases.item[by_customer]
        counts = np.bincount(purchases.customer, minlength=num_customers)
        self.start = np.cumsum(counts) - counts

    def before(self, day: int, customers: np.ndarray, max_len: int) -> tuple[np.ndarray, np.ndarray]:
        """Returns left-padded item sequences [len(customers), max_len] and their lengths."""
        past = self.purchases.customer[: np.searchsorted(self.purchases.day, day)]
        count = np.bincount(past, minlength=len(self.start))[customers]
        start = self.start[customers]
        position = (start + count)[:, None] + np.arange(-max_len, 0)
        sequence = np.where(position >= start[:, None], self.items[np.maximum(position, 0)], 0)
        return sequence.astype(np.int32), np.minimum(count, max_len).astype(np.int32)


# --------------------------------------------------------------- splits

def week_examples(bought: Purchases, histories: Histories, start: int, max_len: int) -> dict:
    """One row per shopper who bought something in the 7 days from `start`.

    The input is what they bought before `start`; the targets are what they bought that week.
    Row r's targets are target_item[target_row == r].
    """
    week = bought.window(start, start + 7)
    pairs = np.unique(np.stack([bought.customer[week], bought.item[week]], axis=1), axis=0)
    customers, row = np.unique(pairs[:, 0], return_inverse=True)
    sequence, length = histories.before(start, customers, max_len)
    return {
        "customer": customers,
        "seq_matrix": sequence,
        "seq_lengths": length,
        "target_row": row.astype(np.int32),
        "target_item": pairs[:, 1].astype(np.int32),
    }


def training_examples(bought: Purchases, histories: Histories, cutoff: int, weeks: int, max_len: int) -> dict:
    """Stacks the `weeks` one-week examples before `cutoff`. No purchase on or after `cutoff` is used."""
    parts, rows = [], 0
    for w in range(weeks, 0, -1):
        part = week_examples(bought, histories, cutoff - 7 * w, max_len)
        part["target_row"] = part["target_row"] + rows
        rows += len(part["customer"])
        parts.append(part)
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


def popular_items(purchases: Purchases, cutoff: int, days: int = 7, k: int = 200) -> np.ndarray:
    """The k items bought most often in the `days` before `cutoff`, best first."""
    counts = np.bincount(purchases.item[purchases.window(cutoff - days, cutoff)])
    best = np.argsort(-counts, kind="stable")[:k]
    return best[counts[best] > 0].astype(np.int32)


def items_on_sale(purchases: Purchases, cutoff: int, num_items: int, days: int = 28) -> np.ndarray:
    """The items worth searching at `cutoff`: sold in the last `days` days, or not sold yet (new).

    Everything else, about 70% of the catalog, has sold before but stopped selling.
    """
    sold_before = np.unique(purchases.item[purchases.window(0, cutoff)])
    sold_recently = np.unique(purchases.item[purchases.window(cutoff - days, cutoff)])
    discontinued = np.setdiff1d(sold_before, sold_recently)
    return np.setdiff1d(np.arange(1, num_items + 1), discontinued).astype(np.int32)


# --------------------------------------------------------------- saving

def save_rows(folder: Path, name: str, rows: dict, customers: pd.DataFrame) -> None:
    """Saves rows under the file names and keys that src/train.py reads."""
    who = rows["customer"]
    np.savez_compressed(
        folder / f"{name}_data.npz",
        customer_ids=customers["customer_id"].to_numpy(dtype=object)[who].astype("U64"),
        seq_matrix=rows["seq_matrix"],
        seq_lengths=rows["seq_lengths"],
        **shopper_features(rows, customers),
        target_row=rows["target_row"],
        target_item=rows["target_item"],
    )
    ends = np.cumsum(np.bincount(rows["target_row"], minlength=len(who))).tolist()
    items = rows["target_item"].tolist()
    targets = {str(r): items[start:end] for r, (start, end) in enumerate(zip([0] + ends, ends))}
    (folder / f"{name}_targets.json").write_text(json.dumps(targets), encoding="utf-8")


def load_customers(raw_dir: Path) -> pd.DataFrame:
    """Shopper features, prepared by the same rules as src/data.py."""
    customers = pd.read_csv(raw_dir / "customers.csv", usecols=["customer_id", "age", "club_member_status"])
    age = customers["age"].fillna(customers["age"].median())
    customers["age_norm"] = ((age - 35.0) / 15.0).astype(np.float32)
    status = customers["club_member_status"].map({"ACTIVE": 1, "PRE-CREATE": 2, "LEFT CLUB": 3})
    customers["status_idx"] = status.fillna(0).astype(np.int64)
    return customers[["customer_id", "age_norm", "status_idx"]]


def shopper_features(rows: dict, customers) -> dict:
    """Age and club status for each row. `customers` can be load_customers() or customers.npz."""
    who = rows["customer"]
    return {key: np.asarray(customers[key])[who] for key in ("age_norm", "status_idx")}


def fingerprint(*arrays: np.ndarray) -> str:
    """A short hash of the contents. Two people with the same data get the same one."""
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()[:16]


def check_fingerprints(found: dict, update: bool) -> None:
    """Compares this run's data with the version the team agreed on."""
    if update or not FINGERPRINTS.exists():
        FINGERPRINTS.write_text(json.dumps(found, indent=2) + "\n", encoding="utf-8")
        print(f"Saved fingerprints to {FINGERPRINTS}")
        return
    expected = json.loads(FINGERPRINTS.read_text(encoding="utf-8"))
    wrong = [name for name in expected if expected[name] != found.get(name)]
    if wrong:
        raise SystemExit(f"Your data differs from the team's: {', '.join(wrong)}. Check your CSVs and configs/contract.yaml.")
    print("Data matches the team's version.")


# ----------------------------------------------------------------- main

def prepare(contract: dict) -> dict:
    """Builds and saves everything. Returns the data fingerprints."""
    raw, out = Path(contract["raw_dir"]), Path(contract["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    max_len = contract["max_seq_len"]

    print("Encoding the catalog...")
    articles = load_articles(raw)
    article_ids = articles["article_id"].to_numpy()
    codes, labels = encode_metadata(articles)
    index_to_article = np.concatenate([[0], article_ids]).astype(np.int64)
    mapping = {"article_to_idx": {int(a): i + 1 for i, a in enumerate(article_ids)}, "num_items": len(article_ids)}
    np.save(out / "idx_to_article.npy", index_to_article)
    np.save(out / "item_features.npy", codes)
    np.save(out / "item_text.npy", encode_text(articles))
    (out / "item_features.json").write_text(json.dumps(labels, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "article_mapping.json").write_text(json.dumps(mapping), encoding="utf-8")

    print("Reading purchases (about a minute)...")
    customers = load_customers(raw)
    np.savez(out / "customers.npz", age_norm=customers["age_norm"], status_idx=customers["status_idx"])
    purchases = read_purchases(raw, article_ids, pd.Index(customers["customer_id"]))
    np.savez(out / "purchases.npz", day=purchases.day, customer=purchases.customer, item=purchases.item)
    print(f"  {len(article_ids):,} items, {len(customers):,} customers, {len(purchases.day):,} purchases")

    prints = {"item_mapping": fingerprint(index_to_article), "item_features": fingerprint(codes)}
    histories = Histories(purchases, len(customers))
    for name, date in contract["cutoffs"].items():
        cutoff = to_day(date)
        train = training_examples(purchases, histories, cutoff, contract["train_weeks"], max_len)
        evaluation = week_examples(purchases, histories, cutoff, max_len)

        folder = out / name
        folder.mkdir(exist_ok=True)
        save_rows(folder, "train", train, customers)
        save_rows(folder, "test", evaluation, customers)
        np.save(folder / "popularity_top200.npy", popular_items(purchases, cutoff))
        np.save(folder / "on_sale.npy", items_on_sale(purchases, cutoff, len(article_ids)))
        (folder / "article_mapping.json").write_text(json.dumps(mapping), encoding="utf-8")

        prints[name] = fingerprint(*(rows[key] for rows in (train, evaluation) for key in ("seq_matrix", "target_row", "target_item")))
        print(
            f"  {name:12s} predicts 7 days from {date}: {len(evaluation['customer']):,} shoppers "
            f"({(evaluation['seq_lengths'] == 0).sum():,} new), {len(train['target_item']):,} training pairs"
        )
    return prints


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the shared data splits.")
    parser.add_argument("--update-fingerprints", action="store_true", help="make this run the team's agreed version")
    args = parser.parse_args()
    check_fingerprints(prepare(load_contract()), args.update_fingerprints)
