"use client";

import { ChevronDown, SlidersHorizontal, X } from "lucide-react";
import { categories, type Profile } from "@/app/catalog";

export function ShopToolbar({
  category,
  onCategoryChange,
  sort,
  sorts,
  onSortChange,
  filters,
  resultCount,
  onOpenFilters,
  onClearFilters,
}: {
  category: string;
  onCategoryChange: (c: string) => void;
  sort: string;
  sorts: string[];
  onSortChange: (s: string) => void;
  filters: Profile;
  resultCount: number;
  onOpenFilters: () => void;
  onClearFilters: () => void;
}) {
  const count = filters.colors.length + filters.styles.length;

  return (
    <>
      <div className="toolbar">
        <div className="chips categories">
          {["All", ...categories].map((c) => (
            <button
              className="pill"
              key={c}
              aria-pressed={category === c}
              onClick={() => onCategoryChange(c)}
            >
              {c}
            </button>
          ))}
        </div>
        <div className="controls">
          <button className="control" onClick={onOpenFilters}>
            <SlidersHorizontal size={17} />
            Filters{count > 0 && " (" + count + ")"}
          </button>
          <label className="control sorting">
            {sort}
            <ChevronDown size={16} />
            <select
              aria-label="Sort products"
              value={sort}
              onChange={(e) => onSortChange(e.target.value)}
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
            {resultCount} results ·{" "}
            {[...filters.colors, ...filters.styles].join(", ")}
          </span>
          <button onClick={onClearFilters}>
            Clear filters <X size={14} />
          </button>
        </div>
      )}
    </>
  );
}
