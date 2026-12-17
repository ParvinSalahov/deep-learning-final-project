"use client";

import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { SlidersHorizontal, Heart } from "lucide-react";
import { catalog, rank, trending } from "@/app/catalog";
import { useShop, Grid } from "@/app/store";

export function ForYouFeed() {
  const { profile, edit } = useShop();
  const saved = useSearchParams().get("tab") === "favorites";
  const favorites = catalog.filter((p) => profile.favorites.includes(p.id));
  const tags = [...profile.styles, ...profile.colors];
  const personal = tags.length > 0 || favorites.length > 0;
  const items = saved
    ? favorites
    : personal
      ? rank(profile).reranked
      : trending;

  return (
    <>
      <div className="intro">
        <h1>
          For <em>You</em>
        </h1>
      </div>
      <div className="profile">
        <div>
          <h2>Your style</h2>
          <p>
            {tags.length
              ? tags.join("  ·  ")
              : "Pick styles and colors to shape your recommendations."}
          </p>
        </div>
        <button className="control" onClick={edit}>
          <SlidersHorizontal size={17} />
          Edit preferences
        </button>
      </div>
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
          {personal
            ? "Based on your favorites and style preferences"
            : "Trending pieces to get you started"}
        </p>
      )}
      {items.length ? (
        <Grid items={items} />
      ) : (
        <div className="empty">
          <Heart size={32} />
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
