import numpy as np
import pandas as pd
import pytest

from build_demo import DEMO, build_data
from demo_data import load_shop
from prepare_data import METADATA, load_contract, prepare

CUTOFFS = {"validation": "2020-09-09", "test": "2020-09-16"}


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    """160 articles, 50 customers and 4,000 purchases in the real file format."""
    raw, processed = tmp_path_factory.mktemp("raw"), tmp_path_factory.mktemp("processed")
    rng = np.random.default_rng(0)

    article_ids = np.sort(rng.choice(np.arange(100_001, 900_000), 80, replace=False))[:, None] * 1000 + [1, 2]
    article_ids = article_ids.ravel()
    articles = pd.DataFrame({"article_id": [f"{a:010d}" for a in article_ids], "product_code": article_ids // 1000})
    for column, name_column in METADATA.items():
        articles[column] = rng.integers(0, 5, len(articles))
        articles[name_column] = "name " + articles[column].astype(str)
    words = [f"word{i}" for i in range(100)]
    articles["prod_name"] = rng.choice(words, len(articles))
    articles["detail_desc"] = [" ".join(rng.choice(words, 30)) for _ in range(len(articles))]
    articles.sample(frac=1, random_state=0).to_csv(raw / "articles.csv", index=False)

    customer_ids = sorted(f"{v:064x}" for v in rng.integers(1, 2**62, 50))
    customers = pd.DataFrame({"customer_id": customer_ids, "age": rng.integers(18, 70, 50).astype(float)})
    customers.loc[::7, "age"] = np.nan
    customers["club_member_status"] = rng.choice(["ACTIVE", "PRE-CREATE", "LEFT CLUB", None], 50)
    customers.to_csv(raw / "customers.csv", index=False)

    purchases = pd.DataFrame({
        "t_dat": np.sort(rng.choice(pd.date_range("2020-06-20", "2020-09-22").strftime("%Y-%m-%d"), 4000)),
        "customer_id": rng.choice(customer_ids, 4000),
        "article_id": rng.choice(articles["article_id"], 4000),
    })
    # Make some shoppers appear for the first time in the test week.
    purchases = purchases[~(purchases["customer_id"].isin(customer_ids[:5]) & (purchases["t_dat"] < CUTOFFS["test"]))]
    # Article 1 stops selling in July. Article 2 goes on sale in the test week.
    first, second = (f"{a:010d}" for a in article_ids[:2])
    purchases = purchases[~((purchases["article_id"] == first) & (purchases["t_dat"] >= "2020-08-01"))]
    purchases = purchases[~((purchases["article_id"] == second) & (purchases["t_dat"] < CUTOFFS["test"]))]
    purchases.to_csv(raw / "transactions_train.csv", index=False)

    contract = {**load_contract(), "cutoffs": CUTOFFS, "train_weeks": 3, "raw_dir": raw, "processed_dir": processed}
    prepare(contract)
    purchases["item"] = np.searchsorted(article_ids, purchases["article_id"].astype(int)) + 1
    return {"raw": raw, "processed": processed, "purchases": purchases, "article_ids": article_ids, "customers": customer_ids, "contract": contract}


@pytest.fixture(scope="session")
def demo(tmp_path_factory):
    """The real shop with 600 shoppers instead of 20,000."""
    folder = tmp_path_factory.mktemp("demo")
    shop = {**load_shop(DEMO / "configs/shop.yaml"), "shoppers": 600}
    contract = {**load_contract(DEMO / "configs/contract.yaml"), "raw_dir": folder / "raw", "processed_dir": folder / "processed"}
    build_data(shop, contract)
    tables = {path.stem: pd.read_csv(path) for path in (folder / "raw").glob("*.csv")}
    return {"shop": shop, "contract": contract, **tables}
