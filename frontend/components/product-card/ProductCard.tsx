import Link from "next/link";
import { palette, type Product } from "@/app/catalog";
import { FavoriteButton } from "@/components/favorite-button/FavoriteButton";
import { Garment } from "@/components/garment/Garment";

export function ProductCard({ product }: { product: Product }) {
  return (
    <article className="card">
      <Link href={"/products?id=" + product.id}>
        <Garment product={product} />
        {product.trending_rank <= 24 && <span className="badge">Trending</span>}
        <div className="card-info">
          <h3>{product.name}</h3>
          <span>${product.price}</span>
        </div>
        <small className="swatch">
          <i style={{ background: palette[product.color][1] }} />
          {product.color}
        </small>
      </Link>
      <FavoriteButton product={product} />
    </article>
  );
}
