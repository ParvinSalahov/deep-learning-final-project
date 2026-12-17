"use client";
import { useState } from "react";
import { catalog, emptyProfile, type Profile } from "./catalog";
import { FilterModal } from "@/components/filter-modal/FilterModal";
import { ProductGrid } from "@/components/product-grid/ProductGrid";
import { ShopToolbar } from "@/components/shop-toolbar/ShopToolbar";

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

export default function Shop() {
  const [category, setCategory] = useState("All");
  const [sort, setSort] = useState(sorts[0]);
  const [filters, setFilters] = useState(emptyProfile);
  const [filtersOpen, setFiltersOpen] = useState(false);

  const base = catalog.filter(
    (p) => category === "All" || p.category === category,
  );
  const products = filter(base, filters);
  if (sort === sorts[1]) products.sort((a, b) => b.popularity - a.popularity);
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
        <ProductGrid items={products} />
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
