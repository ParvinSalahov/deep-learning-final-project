"""Invent the demo shop: its products, shoppers, purchases, preferences and favorites.

demo/configs/shop.yaml describes the shop. The files come out in the same format as the H&M
data, so every other script in the project can read them. No H&M data is used.

src/build_demo.py runs this together with the other steps.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from prepare_data import METADATA

GIFT_SHARE = 0.12  # purchases that have nothing to do with the shopper's own taste


def load_shop(path: str | Path = "configs/shop.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def pick(options: list, rng: np.random.Generator):
    return options[rng.integers(len(options))]


# ------------------------------------------------------------- products

def design_styles(shop: dict, cut: str, fabric: str) -> list[str]:
    """The styles that suit both the cut and the fabric."""
    return [style for style in shop["cuts"][cut] if style in shop["fabrics"][fabric]["styles"]]


def make_designs(shop: dict, rng: np.random.Generator) -> list[dict]:
    """Every design in the order it is released, before it is split into colors."""
    designs = []
    for type_name, kind in shop["types"].items():
        used = dict.fromkeys(shop["styles"], 0)
        pairs = [(c, f) for c in kind["cuts"] for f in kind["fabrics"] if design_styles(shop, c, f)]
        for i in rng.permutation(len(pairs))[: kind["designs"]]:
            cut, fabric_name = pairs[i]
            fabric = shop["fabrics"][fabric_name]
            style = min(design_styles(shop, cut, fabric_name), key=used.get)  # keeps the styles balanced
            used[style] += 1
            detail = pick([text for text, styles in kind["details"].items() if style in styles], rng)
            cut_text = cut.capitalize()
            if not kind.get("plural"):
                article = "An" if cut[0] in "AEIOU" else "A"
                cut_text = f"{article} {cut_text if cut == 'A-Line' else cut.lower()}"
            price = kind["price"] * fabric["price"] * rng.uniform(0.92, 1.12)
            designs.append({
                "name": kind["name"].format(cut=cut, fabric=fabric_name),
                "description": f"{cut_text} {kind['text']} in {fabric['text']}, with {detail}. "
                               f"{pick(shop['styles'][style]['closings'], rng)}",
                "price": int(round(price / 5) * 5 - 1),
                "type": type_name,
                "style": style,
                "fabric_name": fabric_name,
            })
    return [designs[i] for i in rng.permutation(len(designs))]


def make_products(shop: dict, rng: np.random.Generator) -> pd.DataFrame:
    """One row per product, which is a design in one color, in article_id order.

    An ID is the design number and three digits for the color: 1001003 is design 1001 in Camel.
    Design numbers follow the release order, as they do at H&M.
    """
    designs = make_designs(shop, rng)
    color_names = list(shop["colors"])
    opening = len(designs) // 2  # half the range is there on the first day, the rest arrives weekly
    rows = []
    for number, design in enumerate(designs):
        week = 0 if number < opening else 1 + (number - opening) * (shop["weeks"] - 1) // (len(designs) - opening)
        allowed = shop["types"][design["type"]].get("colors", color_names)
        for color in sorted(rng.permutation(allowed)[: rng.integers(3, 6)], key=color_names.index):
            rows.append({
                "id": (1001 + number) * 1000 + color_names.index(color) + 1,
                "design": number,
                **design,
                "color": str(color),
                "launch_week": week,
            })
    products = pd.DataFrame(rows)
    products["category"] = products["type"].map(lambda t: shop["types"][t]["category"])
    products["shape"] = products["type"].map(lambda t: shop["types"][t]["shape"])
    products["fabric"] = products["fabric_name"].map(lambda f: shop["fabrics"][f]["text"].capitalize())
    launch = np.datetime64(shop["first_day"]) + products["launch_week"].to_numpy() * np.timedelta64(7, "D")
    products["launched_on"] = launch.astype(str)
    return products


def to_articles(shop: dict, products: pd.DataFrame) -> pd.DataFrame:
    """The products in the columns of H&M's articles.csv, followed by what only the site needs."""
    types, fabrics, colors = shop["types"], shop["fabrics"], shop["colors"]

    def look_up(column: str, table: dict, key: str) -> pd.Series:
        return products[column].map({name: row[key] for name, row in table.items()})

    fields = {  # H&M column -> the product's value and all possible values in order
        "product_type_no": (products["type"], types),
        "product_group_name": (products["category"], [t["category"] for t in types.values()]),
        "garment_group_no": (look_up("fabric_name", fabrics, "group"), [f["group"] for f in fabrics.values()]),
        "graphical_appearance_no": (products["fabric_name"], fabrics),
        "colour_group_code": (products["color"], colors),
        "perceived_colour_value_id": (look_up("color", colors, "tone"), ["Light", "Medium", "Dark"]),
        "perceived_colour_master_id": (look_up("color", colors, "family"), [c["family"] for c in colors.values()]),
        "department_no": (look_up("type", types, "department"), [t["department"] for t in types.values()]),
        "section_no": (products["style"], shop["styles"]),
        "index_code": (products["category"].where(products["category"] == "Accessories", "Clothing"), ["Clothing", "Accessories"]),
        "index_group_no": (pd.Series("Womenswear", index=products.index), ["Womenswear"]),
    }
    articles = pd.DataFrame({"article_id": products["id"], "product_code": products["id"] // 1000, "prod_name": products["name"]})
    for number_column, name_column in METADATA.items():
        values, order = fields[number_column]
        articles[number_column] = values.map({value: i + 1 for i, value in enumerate(dict.fromkeys(order))})
        articles[name_column] = values  # product_group_name has no number, so this overwrites it
    articles["detail_desc"] = products["description"]
    return articles.join(products[["price", "shape", "fabric", "launched_on"]])


# ------------------------------------------------------------- shoppers

@dataclass
class Shoppers:
    """Who shops here. The weights say how much each shopper likes each option."""

    style: np.ndarray   # [shoppers, styles]
    color: np.ndarray   # [shoppers, colors]
    type: np.ndarray    # [shoppers, types]
    joined: np.ndarray  # first week they might visit
    visits: np.ndarray  # average visits a week

    def __len__(self) -> int:
        return len(self.joined)

    def likes(self, products: dict, who: np.ndarray) -> np.ndarray:
        """How well every product suits each shopper in `who`: [len(who), products]."""
        return (self.style[who][:, products["style"]]
                * self.color[who][:, products["color"]]
                * self.type[who][:, products["type"]])


def make_shoppers(shop: dict, rng: np.random.Generator) -> Shoppers:
    """Most shoppers favor one or two styles and up to three colors. The demo shoppers come first."""
    n, styles, colors = shop["shoppers"], list(shop["styles"]), list(shop["colors"])
    everyone = np.arange(n)

    share = np.array([shop["styles"][s]["share"] for s in styles])
    first = rng.choice(len(styles), size=n, p=share / share.sum())
    style = np.full((n, len(styles)), 0.05)
    second = rng.random(n) < 0.5
    style[everyone[second], rng.integers(len(styles), size=n)[second]] = 0.5
    style[everyone, first] = 1.0

    appeal = np.array([shop["colors"][c]["appeal"] for c in colors])
    favorites = np.argsort(-np.log(appeal) - rng.gumbel(size=(n, len(colors))), axis=1)
    color = np.full((n, len(colors)), 0.08)
    number = rng.integers(1, 4, size=n)
    for rank, weight in enumerate([1.0, 0.7, 0.5]):
        has = number > rank
        color[everyone[has], favorites[has, rank]] = weight

    joined = np.where(rng.random(n) < 0.55, 0, rng.integers(1, shop["weeks"], size=n))
    shoppers = Shoppers(style, color, 0.05 + rng.exponential(size=(n, len(shop["types"]))), joined, rng.gamma(1.2, 0.25, size=n))

    for row, demo in enumerate(shop["demo_shoppers"].values()):
        style[row] = [1.0 if s in demo["styles"] else 0.02 for s in styles]
        color[row] = [1.0 if c in demo["colors"] else 0.03 for c in colors]
        shoppers.type[row] = 1.0
        joined[row] = 0
    return shoppers


def customer_ids(count: int) -> np.ndarray:
    return np.char.add("S", np.char.zfill(np.arange(1, count + 1).astype(str), 6))


def make_preferences(shop: dict, shoppers: Shoppers, rng: np.random.Generator) -> pd.DataFrame:
    """The styles and colors that 60% of shoppers picked when the site asked them."""
    answered = rng.random(len(shoppers)) < 0.6
    answered[: len(shop["demo_shoppers"])] = True
    rows = []
    for kind, weights, names in (("style", shoppers.style, shop["styles"]), ("color", shoppers.color, shop["colors"])):
        who, option = np.nonzero((weights >= 0.5) & answered[:, None])
        rows.append(pd.DataFrame({"customer_id": customer_ids(len(shoppers))[who], "kind": kind, "value": np.array(list(names))[option]}))
    return pd.concat(rows, ignore_index=True)


# ------------------------------------------------- purchases and favorites

def weekly_appeal(shop: dict, products: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """How much attention every product gets in every week, whoever is shopping: [weeks, products].

    Some designs sell better than others, summer fabrics give way to winter ones, new products
    get a boost, and trends come and go. A product gets nothing before its launch.
    """
    weeks, design = shop["weeks"], products["design"].to_numpy()
    base = np.exp(rng.normal(0, 0.8, design.max() + 1)[design] + rng.normal(0, 0.3, len(products)))
    base *= products["color"].map(lambda c: shop["colors"][c]["appeal"]).to_numpy()

    trend = np.zeros((weeks, design.max() + 1))
    for week in range(1, weeks):
        trend[week] = 0.8 * trend[week - 1] + rng.normal(0, 0.25, trend.shape[1])

    winter = np.linspace(0, 1, weeks)[:, None]  # June to November
    season = products["fabric_name"].map(lambda f: shop["fabrics"][f]["season"]).to_numpy()
    weather = np.select([season == "warm", season == "cold"], [1.6 - 1.3 * winter, 0.3 + 1.3 * winter], 1.0)

    age = np.arange(weeks)[:, None] - products["launch_week"].to_numpy()
    novelty = np.where(products["launch_week"] > 0, 1 + 1.5 * np.exp(-np.maximum(age, 0) / 2), 1.0)
    return np.where(age >= 0, base * np.exp(trend[:, design]) * weather * novelty, 0.0)


def choose_products(shop: dict, products: pd.DataFrame, shoppers: Shoppers, appeal: np.ndarray,
                    who: np.ndarray, week: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Picks one product row for every shopper in `who`, who is shopping in that `week`."""
    codes = {
        "style": products["style"].map(list(shop["styles"]).index).to_numpy(),
        "color": products["color"].map(list(shop["colors"]).index).to_numpy(),
        "type": products["type"].map(list(shop["types"]).index).to_numpy(),
    }
    is_gift = (rng.random(len(who)) < GIFT_SHARE) & (who >= len(shop["demo_shoppers"]))
    draw = rng.random(len(who))
    chosen = np.empty(len(who), dtype=np.int64)
    for start in range(0, len(who), 2000):
        rows = slice(start, start + 2000)
        weights = np.where(is_gift[rows, None], 1.0, shoppers.likes(codes, who[rows])) * appeal[week[rows]]
        total = weights.cumsum(axis=1)
        chosen[rows] = (total <= draw[rows, None] * total[:, -1:]).sum(axis=1)
    return chosen


def make_visits(shop: dict, shoppers: Shoppers, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Who buys something and when, in minutes since the first day. One entry per item bought."""
    demo, weeks = shop["demo_shoppers"], shop["weeks"]
    count = rng.poisson(np.where(np.arange(weeks) >= shoppers.joined[:, None], shoppers.visits[:, None], 0))
    count[: len(demo)] = 0
    who, week = (np.repeat(index, count.ravel()) for index in np.indices(count.shape).reshape(2, -1))

    own_who = np.repeat(np.arange(len(demo)), [d["purchases"] for d in demo.values()])
    own_week = np.concatenate([np.linspace(weeks - 2, 2, d["purchases"]).astype(int) for d in demo.values()])
    who, week = np.concatenate([who, own_who]), np.concatenate([week, own_week])

    minute = (week * 7 + rng.integers(7, size=len(who))) * 1440 + rng.integers(8 * 60, 23 * 60, size=len(who))
    items = 1 + rng.poisson(0.6, size=len(who))
    items[len(items) - len(own_who):] = 1
    return np.repeat(who, items), np.repeat(minute, items)


def make_favorites(shop: dict, shoppers: Shoppers, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Who saves a product and when. 45% of shoppers use favorites."""
    count = np.where(rng.random(len(shoppers)) < 0.45, 1 + rng.poisson(1.5, len(shoppers)), 0)
    count[: len(shop["demo_shoppers"])] = [d["favorites"] for d in shop["demo_shoppers"].values()]
    who = np.repeat(np.arange(len(shoppers)), count)
    last = np.where(who < len(shop["demo_shoppers"]), shop["weeks"] - 1, shop["weeks"])
    week = shoppers.joined[who] + (rng.random(len(who)) * (last - shoppers.joined[who])).astype(int)
    return who, (week * 7 + rng.integers(7, size=len(who))) * 1440 + rng.integers(8 * 60, 23 * 60, size=len(who))


def event_table(shop: dict, products: pd.DataFrame, who: np.ndarray, minute: np.ndarray, item: np.ndarray, time_name: str) -> pd.DataFrame:
    """Puts events in time order. If a shopper picks the same product twice in a week, the first one counts."""
    moment = np.datetime64(shop["first_day"], "m") + minute.astype("timedelta64[m]")
    events = pd.DataFrame({
        "t_dat": moment.astype("datetime64[D]").astype(str),
        "customer_id": customer_ids(shop["shoppers"])[who],
        "article_id": products["id"].to_numpy()[item],
        "price": products["price"].to_numpy()[item],
        time_name: np.char.replace(moment.astype("datetime64[s]").astype(str), "T", " "),
        "week": minute // (7 * 1440),
    })
    events = events.sort_values([time_name, "customer_id", "article_id"], ignore_index=True)
    return events.drop_duplicates(["customer_id", "article_id", "week"]).drop(columns="week")


# ----------------------------------------------------------------- main

def make_shop(shop: dict) -> dict[str, pd.DataFrame]:
    """Every table of the demo dataset. The same `shop` always gives the same tables."""
    # One random stream per step, so changing one step leaves the others as they were.
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(shop["seed"]).spawn(6)]
    products = make_products(shop, streams[0])
    shoppers = make_shoppers(shop, streams[1])
    appeal = weekly_appeal(shop, products, streams[2])

    tables = {}
    for name, time_name, make_events, rng in (
        ("transactions_train", "purchased_at", make_visits, streams[3]),
        ("favorites", "saved_at", make_favorites, streams[4]),
    ):
        who, minute = make_events(shop, shoppers, rng)
        item = choose_products(shop, products, shoppers, appeal, who, minute // (7 * 1440), rng)
        tables[name] = event_table(shop, products, who, minute, item, time_name)

    tables["preferences"] = make_preferences(shop, shoppers, streams[5])
    tables["articles"] = to_articles(shop, products)
    # The site never asks for an age or a club card. Everyone gets the neutral values that
    # inference uses when they are missing: age 35 becomes age_norm 0, no status becomes 0.
    tables["customers"] = pd.DataFrame({"customer_id": customer_ids(len(shoppers)), "age": 35, "club_member_status": ""})
    return tables


def write_shop(tables: dict[str, pd.DataFrame], raw_dir: str | Path) -> None:
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(raw_dir / f"{name}.csv", index=False, lineterminator="\n")
