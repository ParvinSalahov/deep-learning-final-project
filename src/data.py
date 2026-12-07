import json
import yaml
import numpy as np
import pandas as pd
from pathlib import Path


def load_config(config_path: str = "configs/shopper_config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def prepare_shopper_data(cfg: dict) -> None:
    raw_dir = Path(cfg["data"]["raw_dir"])
    out_dir = Path(cfg["data"]["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    max_seq_len = cfg["data"]["max_seq_len"]
    train_start = cfg["data"]["train_target_start"]
    test_start = cfg["data"]["test_target_start"]

    print("[1/4] Loading articles and customers metadata...")
    articles = pd.read_csv(
        raw_dir / "articles.csv",
        usecols=["article_id"],
        dtype={"article_id": np.int64},
    )
    customers = pd.read_csv(
        raw_dir / "customers.csv",
        usecols=["customer_id", "age", "club_member_status"],
    )

    # Map article_id -> 1-based index (0 is reserved for sequence padding)
    unique_articles = np.sort(articles["article_id"].unique())
    article_to_idx = {int(aid): idx + 1 for idx, aid in enumerate(unique_articles)}
    idx_to_article = np.array([0] + unique_articles.tolist(), dtype=np.int64)

    with open(out_dir / "article_mapping.json", "w", encoding="utf-8") as f:
        json.dump(
            {"article_to_idx": article_to_idx, "num_items": len(unique_articles)},
            f,
        )
    np.save(out_dir / "idx_to_article.npy", idx_to_article)
    print(f"      Total catalog items: {len(unique_articles):,} (index 0 reserved for PAD)")

    # Normalize customer features
    customers["age_norm"] = (customers["age"].fillna(customers["age"].median()) - 35.0) / 15.0
    status_map = {"ACTIVE": 1, "PRE-CREATE": 2, "LEFT CLUB": 3}
    customers["status_idx"] = customers["club_member_status"].map(status_map).fillna(0).astype(np.int64)
    cust_meta = customers.set_index("customer_id")[["age_norm", "status_idx"]]

    print("[2/4] Loading transactions_train.csv...")
    tx = pd.read_csv(
        raw_dir / "transactions_train.csv",
        usecols=["t_dat", "customer_id", "article_id"],
        dtype={"t_dat": str, "customer_id": str, "article_id": np.int64},
    )
    tx["item_idx"] = tx["article_id"].map(article_to_idx).astype(np.int32)
    print(f"      Total transactions loaded: {len(tx):,}")

    # Chronological splits (strictly preventing future data leakage)
    train_hist = tx[tx["t_dat"] < train_start]
    train_targ = tx[(tx["t_dat"] >= train_start) & (tx["t_dat"] < test_start)]

    test_hist = tx[tx["t_dat"] < test_start]
    test_targ = tx[tx["t_dat"] >= test_start]

    # Recent popularity baseline (top-200 most purchased items in the 7 days prior to test cutoff)
    top200_pop = train_targ["item_idx"].value_counts().head(200).index.to_numpy(dtype=np.int32)
    np.save(out_dir / "popularity_top200.npy", top200_pop)
    print("[3/4] Saved recent popularity top-200 baseline.")

    def build_split(hist_df: pd.DataFrame, targ_df: pd.DataFrame, split_name: str) -> None:
        print(f"[4/4] Building shopper sequences for '{split_name}' split...")
        target_groups = targ_df.groupby("customer_id")["item_idx"].apply(list)
        active_customers = target_groups.index.tolist()

        hist_filtered = hist_df[hist_df["customer_id"].isin(set(active_customers))]
        hist_groups = hist_filtered.groupby("customer_id")["item_idx"].apply(list).to_dict()

        n_users = len(active_customers)
        seq_matrix = np.zeros((n_users, max_seq_len), dtype=np.int32)
        seq_lengths = np.zeros(n_users, dtype=np.int32)
        age_arr = np.zeros(n_users, dtype=np.float32)
        status_arr = np.zeros(n_users, dtype=np.int64)
        targets_dict = {}

        for i, cid in enumerate(active_customers):
            items = hist_groups.get(cid, [])
            if items:
                recent = items[-max_seq_len:]
                seq_lengths[i] = len(recent)
                # Left-padding: [0, 0, ..., item_1, item_2]
                seq_matrix[i, -len(recent):] = recent
            if cid in cust_meta.index:
                age_arr[i] = cust_meta.loc[cid, "age_norm"]
                status_arr[i] = cust_meta.loc[cid, "status_idx"]
            targets_dict[str(i)] = list(set(target_groups[cid]))

        np.savez_compressed(
            out_dir / f"{split_name}_data.npz",
            customer_ids=np.array(active_customers, dtype=object),
            seq_matrix=seq_matrix,
            seq_lengths=seq_lengths,
            age_norm=age_arr,
            status_idx=status_arr,
        )
        with open(out_dir / f"{split_name}_targets.json", "w", encoding="utf-8") as f:
            json.dump(targets_dict, f)

        cold_count = int((seq_lengths == 0).sum())
        print(
            f"      [{split_name}] Completed: {n_users:,} shoppers | "
            f"With history: {n_users - cold_count:,} | Cold-start: {cold_count:,}"
        )

    build_split(train_hist, train_targ, "train")
    build_split(test_hist, test_targ, "test")
    print("Data preparation finished successfully.")


if __name__ == "__main__":
    config = load_config()
    prepare_shopper_data(config)