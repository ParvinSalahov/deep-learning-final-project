"use client";
import { useState } from "react";
import { useShop } from "./store";
import { type Product, emptyProfile, type Profile } from "./catalog";
import { FilterModal } from "@/components/filter-modal/FilterModal";
import { ProductGrid } from "@/components/product-grid/ProductGrid";
import { ShopToolbar } from "@/components/shop-toolbar/ShopToolbar";

const sorts = [
  "Featured",
  "Trending",
  "Price: low to high",
  "Price: high to low",
];

function filter(items: Product[], filters: Profile) {
  return items.filter(
    (p) =>
      (!filters.colors.length || filters.colors.includes(p.color)) &&
      (!filters.styles.length || filters.styles.includes(p.style)),
  );
}

export default function Shop() {
  const { catalog } = useShop();
  const [limit, setLimit] = useState(24);
  const [category, setCategory] = useState("All");
  const [sort, setSort] = useState(sorts[0]);
  const [filters, setFilters] = useState(emptyProfile);
  const [filtersOpen, setFiltersOpen] = useState(false);

  const base = catalog.filter(
    (p) => category === "All" || p.category === category,
  );
  const products = filter(base, filters);
  if (sort === sorts[1])
    products.sort((a, b) => a.trending_rank - b.trending_rank);
  if (sort === sorts[2]) products.sort((a, b) => a.price - b.price);
  if (sort === sorts[3]) products.sort((a, b) => b.price - a.price);

  return (
    <>
      <div className="intro">
        <h1>
          Shop the <em>Collection</em>
        </h1>
      </div>
      <ShopToolbar
        category={category}
        onCategoryChange={setCategory}
        sort={sort}
        sorts={sorts}
        onSortChange={setSort}
        filters={filters}
        resultCount={products.length}
        onOpenFilters={() => setFiltersOpen(true)}
        onClearFilters={() => setFilters(emptyProfile)}
      />
      {products.length ? (
        <>
          <ProductGrid items={products.slice(0, limit)} />
          {products.length > limit && (
            <div className="empty">
              <button className="control" onClick={() => setLimit(limit + 24)}>
                Show more pieces
              </button>
            </div>
          )}
        </>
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
      {filtersOpen && (
        <FilterModal
          initialFilters={filters}
          countResults={(draft) => filter(base, draft).length}
          onApply={setFilters}
          onClose={() => setFiltersOpen(false)}
        />
      )}
    </>
  );
}
