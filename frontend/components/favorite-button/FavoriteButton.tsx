"use client";

import { Heart } from "lucide-react";
import { type Product } from "@/app/catalog";
import { toggle, useShop } from "@/app/store";

export function FavoriteButton({
  product,
  full = false,
}: {
  product: Product;
  full?: boolean;
}) {
  const { profile, save, saving } = useShop();
  const saved = profile.favorites.includes(product.id);
  return (
    <button
      disabled={saving}
      aria-pressed={saved}
      aria-label={
        (saved ? "Remove from favorites, " : "Save to favorites, ") +
        product.name
      }
      className={full ? "primary save" : "heart"}
      onClick={() => save({ favorites: toggle(profile.favorites, product.id) })}
    >
      <Heart size={18} fill={saved ? "currentColor" : "none"} />
      {full && (saved ? "Saved to favorites" : "Save to favorites")}
    </button>
  );
}
