"use client";
import { Suspense, useEffect } from "react";
import { useSearchParams } from "next/navigation";
import { useShop } from "../store";
import { api, resolveItems, useResult, type Ranking } from "../api";
import Link from "next/link";

import { Plus } from "lucide-react";
import { palette } from "../catalog";
import { Breadcrumbs } from "@/components/breadcrumbs/Breadcrumbs";
import { FavoriteButton } from "@/components/favorite-button/FavoriteButton";
import { Garment } from "@/components/garment/Garment";
import { ProductGrid } from "@/components/product-grid/ProductGrid";

export default function ProductPage() {
  return (
    <Suspense fallback={<p>Loading piece…</p>}>
      <Details />
    </Suspense>
  );
}

function Details() {
  const id = useSearchParams().get("id");
  const { catalog } = useShop();
  const item = catalog.find((p) => p.id === id);
  const result = useResult<Ranking>(item ? "similar/" + id : "");
  useEffect(() => {
    if (item) {
      document.title = item.name + " · ÉLAN";
      void api("view", { id: item.id }).catch(() => {});
    }
  }, [item]);
  if (!item)
    return (
      <p>
        Piece unavailable. <Link href="/">Return to shop</Link>
      </p>
    );
  return (
    <>
      <Breadcrumbs category={item.category} name={item.name} />
      <div className="detail">
        <Garment product={item} />
        <div>
          <span className="eyebrow">
            {item.style} · {item.category}
          </span>
          <h1>{item.name}</h1>
          <div className="price">${item.price}</div>
          <p>{item.description}</p>
          <div className="swatch">
            <i style={{ background: palette[item.color][1] }} />
            {item.color}
          </div>
          <FavoriteButton product={item} full />
          <details>
            <summary>
              Material & care <Plus size={18} />
            </summary>
            <p>
              {item.fabric}.{" "}
              {item.category === "Accessories"
                ? "Wipe clean with a soft, dry cloth and store away from sunlight."
                : "Follow the care label and air dry away from direct heat."}
            </p>
          </details>
          <details>
            <summary>
              Why save this piece? <Plus size={18} />
            </summary>
            <p>
              Favorites help tailor your recommendations by style, color and
              category. View your saved pieces in{" "}
              <Link href="/for-you?tab=favorites">For You</Link>.
            </p>
          </details>
        </div>
      </div>
      <h2 className="similar">Similar items</h2>
      {result?.data ? (
        <ProductGrid items={resolveItems(catalog, result.data.product_ids)} />
      ) : (
        <p>{result?.error || "Finding similar pieces…"}</p>
      )}
    </>
  );
}
