"use client";
import { Suspense } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { Heart } from "lucide-react";
import { resolveItems, useResult, type Ranking } from "../api";
import { useShop } from "../store";
import { ProductGrid } from "@/components/product-grid/ProductGrid";
import { StyleProfileCard } from "@/components/style-profile-card/StyleProfileCard";

function Feed() {
  const { profile, edit, catalog, revision } = useShop();
  const saved = useSearchParams().get("tab") === "favorites";
  const favorites = catalog.filter((p) => profile.favorites.includes(p.id));
  const tags = [...profile.styles, ...profile.colors];
  const result = useResult<Ranking>(saved ? "" : "recommend", revision);
  const items = saved
    ? favorites
    : result?.data
      ? resolveItems(catalog, result.data.product_ids)
      : [...catalog]
          .sort((a, b) => a.trending_rank - b.trending_rank)
          .slice(0, 12);
  return (
    <>
      <div className="intro">
        <h1>
          For <em>You</em>
        </h1>
      </div>
      <StyleProfileCard tags={tags} onEdit={edit} />
      <div className="tabs">
        <Link
          aria-current={!saved ? "page" : undefined}
          href="/for-you"
          scroll={false}
        >
          Recommended
        </Link>
        <Link
          aria-current={saved ? "page" : undefined}
          href="/for-you?tab=favorites"
          scroll={false}
        >
          Favorites ({favorites.length})
        </Link>
      </div>
      {!saved && (
        <p className="source">
          {result?.error
            ? "Personalization unavailable. Showing popular pieces."
            : !result
              ? "Finding your recommendations…"
              : !result.data?.fallback
                ? "Based on your favorites and style preferences"
                : "Trending pieces to get you started"}
        </p>
      )}
      {items.length ? (
        <ProductGrid items={items} />
      ) : (
        <div className="empty">
          <Heart size={24} />
          <h2>Your favorites are empty</h2>
          <p>Tap the heart on a piece to save it here.</p>
          <Link className="primary" href="/">
            Explore the collection
          </Link>
        </div>
      )}
    </>
  );
}

export default function ForYou() {
  return (
    <Suspense fallback={<p>Loading your collection…</p>}>
      <Feed />
    </Suspense>
  );
}
