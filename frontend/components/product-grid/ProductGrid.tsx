import { type Product } from "@/app/catalog";
import { ProductCard } from "@/components/product-card/ProductCard";

export function ProductGrid({ items }: { items: Product[] }) {
  return (
    <div className="grid-products">
      {items.map((p) => (
        <ProductCard key={p.id} product={p} />
      ))}
    </div>
  );
}
