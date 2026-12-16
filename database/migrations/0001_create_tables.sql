-- Tables behind the storefront. A product's id is the article_id that the models return.

CREATE TABLE categories (
  name TEXT PRIMARY KEY,
  position INTEGER NOT NULL            -- order of the tabs on the site
);

CREATE TABLE products (
  id INTEGER PRIMARY KEY,
  name TEXT NOT NULL,
  description TEXT NOT NULL,
  price INTEGER NOT NULL CHECK (price > 0),
  category TEXT NOT NULL REFERENCES categories (name),
  type TEXT NOT NULL,                  -- Sweater, Jeans, Coat, ...
  shape TEXT NOT NULL,                 -- which drawing the site shows
  color TEXT NOT NULL,
  style TEXT NOT NULL,
  fabric TEXT NOT NULL,
  launched_on TEXT NOT NULL,
  popularity INTEGER NOT NULL CHECK (popularity BETWEEN 0 AND 100),
  trending_rank INTEGER NOT NULL       -- 1 is the best-seller of the last seven days
);

CREATE INDEX products_by_trend ON products (trending_rank);
CREATE INDEX products_by_category ON products (category, trending_rank);
CREATE INDEX products_by_style ON products (style, trending_rank);
CREATE INDEX products_by_color ON products (color, trending_rank);

-- One row per browser. The id is a long random string that only that browser's cookie holds.
-- Rows with a demo_name are ready-made shoppers. A visitor must never get one as their own session.
CREATE TABLE sessions (
  id TEXT PRIMARY KEY,
  demo_name TEXT UNIQUE,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE preferences (
  session_id TEXT NOT NULL REFERENCES sessions (id) ON DELETE CASCADE,
  kind TEXT NOT NULL CHECK (kind IN ('style', 'color')),
  value TEXT NOT NULL,
  PRIMARY KEY (session_id, kind, value)
);

-- The primary key keeps a shopper from saving the same product twice.
CREATE TABLE favorites (
  session_id TEXT NOT NULL REFERENCES sessions (id) ON DELETE CASCADE,
  product_id INTEGER NOT NULL REFERENCES products (id) ON DELETE CASCADE,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (session_id, product_id)
);

CREATE TABLE interactions (
  id INTEGER PRIMARY KEY,
  session_id TEXT NOT NULL REFERENCES sessions (id) ON DELETE CASCADE,
  product_id INTEGER NOT NULL REFERENCES products (id) ON DELETE CASCADE,
  type TEXT NOT NULL CHECK (type IN ('view', 'click', 'favorite', 'purchase')),
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX interactions_by_session ON interactions (session_id, type, created_at);
