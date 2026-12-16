import hashlib

import numpy as np
import pandas as pd
import pytest

from build_demo import DEMO
from demo_data import load_shop, make_shop
from prepare_data import METADATA
from preference_encoder import encode_selected_styles

# What the storefront can show. The lists come from frontend/app/catalog.ts.
SITE = {
    "product_group_name": {"Tops", "Bottoms", "Dresses", "Outerwear", "Accessories"},
    "section_name": {"Minimal", "Classic", "Romantic", "Casual", "Tailored"},
    "colour_group_name": {"Ivory", "Burgundy", "Camel", "Sage", "Black", "Blue", "Rose", "Chocolate"},
    "shape": {"knit", "dress", "bag", "blazer", "jeans", "shirt", "skirt", "coat", "shoe", "tee", "cardigan", "pants"},
}


def test_the_same_settings_give_the_same_shop():
    def fingerprint(shop):
        return {name: hashlib.sha256(table.to_csv().encode()).hexdigest() for name, table in make_shop(shop).items()}

    shop = {**load_shop(DEMO / "configs/shop.yaml"), "shoppers": 200}
    assert fingerprint(shop) == fingerprint(shop)
    assert fingerprint(shop)["articles"] != fingerprint({**shop, "seed": 1})["articles"]


def test_products_have_everything_the_site_shows(demo):
    articles = demo["articles"]
    for column, allowed in SITE.items():
        assert set(articles[column]) == allowed
    assert articles["article_id"].is_unique and (articles["price"] > 0).all()
    assert not articles[["prod_name", "detail_desc", "fabric"]].isna().any(axis=None)

    # Colors of one design share a name, and no other design uses it.
    assert (articles["article_id"] // 1000 == articles["product_code"]).all()
    assert articles.groupby("product_code")["prod_name"].nunique().max() == 1
    assert articles.drop_duplicates("product_code")["prod_name"].is_unique


@pytest.mark.parametrize("table", ["transactions_train", "favorites"])
def test_every_event_belongs_to_a_shopper_and_a_product_already_on_sale(demo, table):
    events = demo[table].merge(demo["articles"], on="article_id", how="left")
    assert events["customer_id"].isin(demo["customers"]["customer_id"]).all()
    assert events["launched_on"].notna().all()
    assert (events["t_dat"] >= events["launched_on"]).all()


def test_shoppers_prefer_what_they_say_they_prefer(demo):
    """Otherwise there is nothing for the models to learn."""
    picks = demo["preferences"]
    purchases = demo["transactions_train"].merge(demo["articles"], on="article_id")
    for kind, column, at_random in (("style", "section_name", 1 / 5), ("color", "colour_group_name", 1 / 8)):
        chosen = picks[picks["kind"] == kind].groupby("customer_id")["value"].agg(set)
        bought = purchases[purchases["customer_id"].isin(chosen.index)]
        matches = np.mean([value in chosen[c] for c, value in zip(bought["customer_id"], bought[column])])
        assert matches > 2 * at_random * chosen.map(len).mean()


def test_shop_has_guests_short_histories_and_new_products(demo):
    cutoff = demo["contract"]["cutoffs"]["test"]
    before = demo["transactions_train"].query("t_dat < @cutoff")
    count = before["customer_id"].value_counts().reindex(demo["customers"]["customer_id"], fill_value=0)
    assert (count == 0).any() and count.between(1, 2).any() and (count > 10).any()
    assert (demo["articles"]["launched_on"] >= cutoff).any()


def test_splits_end_with_the_data(demo):
    shop, cutoffs = demo["shop"], demo["contract"]["cutoffs"]
    week = pd.Timedelta(weeks=1)
    rerank_train, validation, test = (pd.Timestamp(cutoffs[name]) for name in ("rerank_train", "validation", "test"))
    assert validation - rerank_train == test - validation == week
    assert test + week == pd.Timestamp(shop["first_day"]) + shop["weeks"] * week


def test_demo_shoppers_follow_the_settings(demo):
    customers = demo["customers"]["customer_id"]
    for customer, settings in zip(customers, demo["shop"]["demo_shoppers"].values()):
        picks = demo["preferences"].query("customer_id == @customer")
        assert set(picks["value"]) == {*settings["styles"], *settings["colors"]}
        history = demo["transactions_train"].query("customer_id == @customer")
        assert len(history) == settings["purchases"]
        assert (history["t_dat"] < demo["contract"]["cutoffs"]["test"]).all()


def test_style_picks_match_what_inference_sends(demo):
    processed, fields = demo["contract"]["processed_dir"], demo["contract"]["site_fields"]
    picks = np.load(processed / "style_picks.npy")
    labels = pd.read_json(processed / "item_features.json", typ="series")
    assert len(picks) == len(demo["customers"])
    for row, customer in enumerate(demo["customers"]["customer_id"][:40]):
        chosen = demo["preferences"].query("customer_id == @customer")
        filled = picks[row][picks[row].any(axis=1)]
        if chosen.empty:
            assert not len(filled)
            continue
        request = {fields[kind]: values.tolist() for kind, values in chosen.groupby("kind", sort=False)["value"]}
        assert np.array_equal(filled, encode_selected_styles(request, labels, list(METADATA)))
