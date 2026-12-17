import Link from "next/link";
import { notFound } from "next/navigation";
import { Plus } from "lucide-react";
import { catalog, palette, similar } from "../../catalog";
import { Breadcrumbs } from "@/components/breadcrumbs/Breadcrumbs";
import { FavoriteButton } from "@/components/favorite-button/FavoriteButton";
import { Garment } from "@/components/garment/Garment";
import { ProductGrid } from "@/components/product-grid/ProductGrid";

type Props = { params: Promise<{ id: string }> };

export function generateStaticParams() {
  return catalog.map(({ id }) => ({ id }));
}

async function getProduct({ params }: Props) {
  const { id } = await params;
  return catalog.find((p) => p.id === id) ?? notFound();
}

export async function generateMetadata(props: Props) {
  return { title: (await getProduct(props)).name };
}

export default async function Details(props: Props) {
  const item = await getProduct(props);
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
      <ProductGrid items={similar(item)} />
    </>
  );
}
