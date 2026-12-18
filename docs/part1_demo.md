# Part 1: demo data and database

The public site can't show H&M data, so it runs on an invented shop. One command creates the shop, splits it by date and loads it into Cloudflare D1:

```
python src/build_demo.py
```

The shop has 1,735 products (434 designs in 3 to 5 colors), 20,000 shoppers and 189,271 purchases between 1 June and 29 November 2026. Everyone who runs the command gets the same files. "Data matches the team's version" confirms it.

| Option | What it does |
|---|---|
| none | builds everything and loads a D1 on your computer; needs Node.js 22.19 or newer and downloads Cloudflare's `wrangler` the first time (about 240 MB) |
| `--data-only` | skips D1 |
| `--remote` | loads the D1 on Cloudflare instead |
| `--update-fingerprints` | accepts the new data after you change `demo/configs/shop.yaml` |

`demo/configs/shop.yaml` describes the products, styles, colors and ready-made shoppers. Change that file, not the generated ones:

| Generated | What it is |
|---|---|
| `demo/data/raw/*.csv` | the shop in H&M's file format, plus `favorites.csv` and `preferences.csv` |
| `demo/data/processed/` | the same files as for H&M, plus `style_picks.npy` |
| `database/seed.sql` | the catalog and the ready-made shoppers, ready for D1 |

## IDs

A product has the same number in the training data, the model output and D1. `1001003` is design 1001 in color 3. The build stops if D1 and the models disagree on the list of products or on the 12 best-sellers.

## Training the demo models (Parts 2, 3 and 4)

`demo/` has the same layout as the project root. Run any of our scripts from inside it and they read and write demo files only, so the H&M models and reports stay untouched.

```
cd demo
python ../src/train.py --split rerank_train       # then validation and test
python ../src/train_reranker.py --epochs 20 --batch-size 512
python ../src/train_preference_encoder.py --split test
```

The demo has far fewer purchases than H&M, so the towers and the reranker need smaller batches and more epochs. `demo/configs/shopper_config.yaml` already has suitable values for `train.py`. To import `src/inference.py` from inside `demo/`, set the environment variable `PYTHONPATH` to `..` first.

Serve the models of the **`test`** split. D1's trending list comes from the same seven days as theirs.

### From the site's choices to a model request

| Site | Model field |
|---|---|
| style | `section_no` |
| color | `colour_group_code` |
| category | `product_group_name` |
| type | `product_type_no` |

A shopper who picks Minimal and Black becomes `selected_styles={"section_no": ["Minimal"], "colour_group_code": ["Black"]}`. The table is also in `demo/configs/contract.yaml` under `site_fields`.

### Cold-start encoder (Part 4)

An earlier draft of this page proposed changing the encoder loss and adding explicit `style_picks.npy` rows, and reported a validation result for that proposed change. **That patch and result are not the current Part 4 implementation or a reproducible project result; do not use them as current guidance.**

The current training and inference contract is documented in the [Part 4 guide](part4.md). The held-out H&M onboarding evaluation uses only pre-cutoff simulated inputs and reports Recall@200 **0.02882** for the preference encoder, **0.03455** for category matching, and **0.18203** for trending. See the [complete test results](../report/part4_cold_start_test.json). The current result does not establish that the encoder's training/inference mismatch or lack of popularity correction caused its lower quality; those remain proposed validation ablations.

## Database (Parts 3 and 4)

`database/migrations` creates the tables and `database/seed.sql` fills them.

| Table | What it holds |
|---|---|
| `products`, `categories` | the catalog, with the field names that the storefront already uses |
| `sessions` | one row per browser |
| `preferences`, `favorites` | what a session picked and saved |
| `interactions` | views, clicks, favorites and purchases with their times |

For the storefront, `id` is now a number (the sample catalog uses strings like `"01"`). `popularity` runs from 0 to 100, so the Trending badge at 94 marks the top 6%. Pictures are drawn from `shape` and `color`, so there are no image files and no licences to track.

Useful queries:

```sql
-- a visitor's session; never hand out a demo shopper's
SELECT id FROM sessions WHERE id = ? AND demo_name IS NULL;

-- catalog page
SELECT * FROM products WHERE category = ? ORDER BY trending_rank LIMIT 24 OFFSET ?;

-- save a favorite; saving it twice changes nothing
INSERT OR IGNORE INTO favorites (session_id, product_id) VALUES (?, ?);

-- recent_purchases for the model, oldest first
SELECT product_id FROM (
  SELECT product_id, created_at FROM interactions
  WHERE session_id = ? AND type = 'purchase' ORDER BY created_at DESC LIMIT 20
) ORDER BY created_at;

-- the fallback when the model service doesn't answer
SELECT * FROM products ORDER BY trending_rank LIMIT 12;
```

### Ready-made shoppers

| `demo_name` | Purchases | Favorites | Likes |
|---|---|---|---|
| Classic neutrals | 14 | 4 | Classic; Ivory, Camel |
| Evening wear | 12 | 3 | Romantic; Burgundy, Black |
| Relaxed weekend | 9 | 3 | Casual; Blue, Sage |
| First order | 1 | 1 | Tailored; Black |
| Just browsing | 0 | 3 | Minimal; Black, Ivory |

The first three match the presets in the Recommendation Lab. A guest needs no row.

We trained all the demo models once and asked them for recommendations for these five shoppers and a guest. Each got 12 different products, all of them in the database.

### Putting it on Cloudflare

```
npx wrangler login
npx wrangler d1 create fashion-demo      # paste the ID it prints into database/wrangler.jsonc
python src/build_demo.py --remote
```

Running the last command again updates the catalog and resets the ready-made shoppers. Visitors keep their sessions and choices. They only lose favorites and history of products that the shop no longer sells. To load the Worker's own local database, add `--config path/to/the/Worker's/wrangler.jsonc`.

On Windows, a local D1 can't use paths longer than 259 characters. If the project is in a folder that deep, the build puts the database in `.fashion-demo` in your user folder and prints the `--persist-to` option that `wrangler dev` then needs.

## Is the data any good?

These are the scores for the demo's test week, 23–29 November (4,698 shoppers), averaged over three training runs. They only show that the demo behaves like a real shop. Don't compare them with the H&M results.

| Method | Recall@200 | NDCG@12 | Recall@200, products first sold that week |
|---|---|---|---|
| Popularity, last 7 days | 0.403 | 0.038 | 0.000 |
| Item-ID tower | 0.541 | 0.086 | 0.071 |
| Metadata tower | **0.636** | **0.111** | **0.532** |
| Hybrid tower | 0.627 | 0.108 | 0.512 |

As with H&M, the item-ID tower can't recommend new products and the other two can. Full numbers are in [demo/report](../demo/report).

## How the shop is invented

- **Products.** A design combines a type, a cut, a fabric and a style that suits both. Half the designs are there from the first day and the rest arrive every Monday.
- **Shoppers.** Each one favors one or two styles and up to three colors, and has their own mix of product types. One in six never buys anything, and the busiest 1% buy more than once a week.
- **Purchases.** The better a product fits the shopper, and the better it sells that week, the likelier it is to be bought. Summer fabrics give way to winter ones, trends come and go, and 12% of purchases are gifts that ignore the shopper's taste.
- **Preferences and favorites.** 60% of shoppers picked styles and colors, and 45% saved products.
