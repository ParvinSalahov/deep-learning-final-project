import Link from "next/link";
import { ChevronRight, Plus } from "lucide-react";
import { palette, similar, type Product } from "@/app/catalog";
import { Favorite, Grid } from "@/app/store";
import { Garment } from "@/app/garment";

export function ProductDetails({ item }: { item: Product }) {
  return (
    <>
      <div className="crumbs">
        <Link href="/">Shop</Link>
        <ChevronRight size={15} />
        {item.category}
        <ChevronRight size={15} />
        {item.name}
      </div>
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
          <Favorite product={item} full />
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
      <Grid items={similar(item)} />
    </>
  );
}
