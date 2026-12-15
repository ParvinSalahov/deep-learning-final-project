"use client";

import { useState } from "react";
import { ChevronDown, SlidersHorizontal, X } from "lucide-react";
import { catalog, categories, emptyProfile, type Profile } from "@/app/catalog";
import { Choices, Grid, Modal } from "@/app/store";

const sorts = [
  "Featured",
  "Trending",
  "Price: low to high",
  "Price: high to low",
];

function filter(items: typeof catalog, filters: Profile) {
  return items.filter(
    (p) =>
      (!filters.colors.length || filters.colors.includes(p.color)) &&
      (!filters.styles.length || filters.styles.includes(p.style)),
  );
}

export function ShopView() {
  const [category, setCategory] = useState("All");
  const [sort, setSort] = useState(sorts[0]);
  const [filters, setFilters] = useState(emptyProfile);
  const [draft, setDraft] = useState<Profile | null>(null);
  const base = catalog.filter(
    (p) => category === "All" || p.category === category,
  );
  const products = filter(base, filters);
  if (sort === sorts[1]) products.sort((a, b) => b.popularity - a.popularity);
  if (sort === sorts[2]) products.sort((a, b) => a.price - b.price);
  if (sort === sorts[3]) products.sort((a, b) => b.price - a.price);
  const count = filters.colors.length + filters.styles.length;

  return (
    <>
      <div className="intro">
        <h1>
          Shop the <em>Collection</em>
        </h1>
      </div>
      <div className="toolbar">
        <div className="chips categories">
          {["All", ...categories].map((c) => (
            <button
              className="pill"
              key={c}
              aria-pressed={category === c}
              onClick={() => setCategory(c)}
            >
              {c}
            </button>
          ))}
        </div>
        <div className="controls">
          <button className="control" onClick={() => setDraft(filters)}>
            <SlidersHorizontal size={17} />
            Filters{count > 0 && " (" + count + ")"}
          </button>
          <label className="control sorting">
            {sort}
            <ChevronDown size={16} />
            <select
              aria-label="Sort products"
              value={sort}
              onChange={(e) => setSort(e.target.value)}
            >
              {sorts.map((s) => (
                <option key={s}>{s}</option>
              ))}
            </select>
          </label>
        </div>
      </div>
      {count > 0 && (
        <div className="active">
          <span>
            {products.length} results ·{" "}
            {[...filters.colors, ...filters.styles].join(", ")}
          </span>
          <button onClick={() => setFilters(emptyProfile)}>
            Clear filters <X size={14} />
          </button>
        </div>
      )}
      {products.length ? (
        <Grid items={products} />
      ) : (
        <div className="empty">
          <h2>No matching pieces</h2>
          <button
            className="primary"
            onClick={() => {
              setFilters(emptyProfile);
              setCategory("All");
            }}
          >
            View all products
          </button>
        </div>
      )}
      {draft && (
        <Modal title="Filters" close={() => setDraft(null)}>
          <Choices values={draft} change={setDraft} />
          <div className="actions">
            <button onClick={() => setDraft(emptyProfile)}>Clear all</button>
            <button
              className="primary"
              onClick={() => {
                setFilters(draft);
                setDraft(null);
              }}
            >
              Show results ({filter(base, draft).length})
            </button>
          </div>
        </Modal>
      )}
    </>
  );
}
