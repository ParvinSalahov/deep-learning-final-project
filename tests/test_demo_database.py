"""D1 is SQLite, so these tests run the real migrations and seed in SQLite."""
import os
from pathlib import Path
import re
import sqlite3

import numpy as np
import pytest

from build_demo import DEMO
from demo_data import load_shop, make_products
from demo_database import DATABASE, check_ids, local_folder, write_seed

SAVE = "INSERT OR IGNORE INTO favorites (session_id, product_id) VALUES (?, ?)"
REMOVE = "DELETE FROM favorites WHERE session_id = ? AND product_id = ?"
SAVED = "SELECT product_id FROM favorites WHERE session_id = ? ORDER BY product_id"


class Database:
    """Answers the same calls as demo_database.D1."""

    def __init__(self, path):
        self.path = path
        self.open()

    def open(self):
        self.connection = sqlite3.connect(self.path, isolation_level=None)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")  # always on in D1

    def query(self, sql, values=()):
        return [dict(row) for row in self.connection.execute(sql, values)]

    def count(self, table):
        return self.query(f"SELECT count(*) AS n FROM {table}")[0]["n"]


@pytest.fixture(scope="session")
def seed(demo, tmp_path_factory):
    path = tmp_path_factory.mktemp("seed") / "seed.sql"
    write_seed(demo["shop"], demo["contract"], path)
    return path.read_text(encoding="utf-8")


@pytest.fixture
def database(seed, tmp_path):
    database = Database(tmp_path / "shop.sqlite")
    for migration in sorted((DATABASE / "migrations").glob("*.sql")):
        database.connection.executescript(migration.read_text(encoding="utf-8"))
    database.connection.executescript(seed)
    yield database
    database.connection.close()


def test_database_and_models_share_the_same_products(database, demo):
    assert check_ids(database, demo["contract"]) == len(demo["articles"])
    database.query("DELETE FROM products WHERE trending_rank = 5")
    with pytest.raises(SystemExit):
        check_ids(database, demo["contract"])


def test_favorites_can_be_saved_once_removed_and_survive_a_restart(database):
    first, second = [row["id"] for row in database.query("SELECT id FROM products LIMIT 2")]
    database.query("INSERT INTO sessions (id) VALUES ('browser-a')")
    for product in (first, first, second):
        database.query(SAVE, ("browser-a", product))
    database.query(REMOVE, ("browser-a", second))
    with pytest.raises(sqlite3.IntegrityError):
        database.query("INSERT INTO favorites (session_id, product_id) VALUES ('browser-a', ?)", (first,))

    database.connection.close()
    database.open()
    assert database.query(SAVED, ("browser-a",)) == [{"product_id": first}]


def test_a_second_browser_sees_none_of_the_first_ones_data(database):
    product = database.query("SELECT id FROM products LIMIT 1")[0]["id"]
    database.query("INSERT INTO sessions (id) VALUES ('browser-a'), ('browser-b')")
    database.query(SAVE, ("browser-a", product))
    assert database.query(SAVED, ("browser-b",)) == []
    database.query(REMOVE, ("browser-b", product))
    assert database.query(SAVED, ("browser-a",)) == [{"product_id": product}]


@pytest.mark.parametrize("sql", [
    "INSERT INTO favorites (session_id, product_id) VALUES ('browser-a', 999)",
    "INSERT INTO favorites (session_id, product_id) SELECT 'nobody', id FROM products LIMIT 1",
    "INSERT INTO preferences (session_id, kind, value) VALUES ('browser-a', 'size', 'M')",
    "INSERT INTO interactions (session_id, product_id, type) SELECT 'browser-a', id, 'sneeze' FROM products LIMIT 1",
])
def test_bad_rows_are_refused(database, sql):
    database.query("INSERT INTO sessions (id) VALUES ('browser-a')")
    with pytest.raises(sqlite3.IntegrityError):
        database.query(sql)


def test_seeding_again_updates_the_catalog_and_keeps_visitors(database, seed):
    product = database.query("SELECT id FROM products LIMIT 1")[0]["id"]
    sizes = {table: database.count(table) for table in ("products", "preferences", "favorites", "interactions")}
    database.query("INSERT INTO sessions (id) VALUES ('browser-a')")
    database.query(SAVE, ("browser-a", product))
    database.query("UPDATE products SET price = 1 WHERE id = ?", (product,))
    database.query("INSERT INTO products SELECT 999, name, description, price, category, type, shape, color, style, fabric, "
                   "launched_on, popularity, trending_rank FROM products LIMIT 1")  # a product the shop no longer sells

    database.connection.executescript(seed)
    assert database.query("SELECT price FROM products WHERE id = ?", (product,))[0]["price"] > 1
    assert database.query(SAVED, ("browser-a",)) == [{"product_id": product}]
    sizes["favorites"] += 1
    assert {table: database.count(table) for table in sizes} == sizes


def test_demo_shoppers_have_their_history(database, demo):
    for name, settings in demo["shop"]["demo_shoppers"].items():
        session = database.query("SELECT id FROM sessions WHERE demo_name = ?", (name,))[0]["id"]
        bought = database.query("SELECT product_id FROM interactions WHERE session_id = ? AND type = 'purchase'", (session,))
        assert len(bought) == settings["purchases"]
        assert database.query(SAVED, (session,))


def test_d1_accepts_the_seed_file(seed):
    """D1 refuses statements over 100 KB and files that open their own transaction."""
    assert max(len(statement.encode()) for statement in seed.split(";\n")) < 100_000
    assert not re.search(r"^\s*(BEGIN|COMMIT|PRAGMA)\b", seed, re.IGNORECASE | re.MULTILINE)


def test_an_unchanged_seed_file_is_left_alone(demo, seed, tmp_path):
    """Git on Windows gives files \\r\\n line endings and reports a change when a script rewrites them."""
    path = tmp_path / "seed.sql"
    path.write_text(seed, encoding="utf-8", newline="\r\n")
    before = path.read_bytes()
    write_seed(demo["shop"], demo["contract"], path)
    assert path.read_bytes() == before


@pytest.mark.skipif(os.name != "nt", reason="only Windows limits the length of a path")
@pytest.mark.parametrize("length, fits", [(130, True), (131, False)])  # measured with wrangler 4.175
def test_the_local_d1_moves_when_its_path_is_too_long(length, fits):
    project = Path("C:/" + "x" * (length - 3))
    assert local_folder(project / "wrangler.jsonc") == (project / ".wrangler/state" if fits else Path.home() / ".fashion-demo")


def test_the_seed_file_in_git_matches_the_settings():
    shop = load_shop(DEMO / "configs/shop.yaml")
    products = make_products(shop, np.random.default_rng(np.random.SeedSequence(shop["seed"]).spawn(6)[0]))
    saved = re.findall(r"^\((\d+), '([^']+)'", (DATABASE / "seed.sql").read_text(encoding="utf-8"), re.MULTILINE)
    assert [(int(i), name) for i, name in saved] == list(zip(products["id"], products["name"]))
