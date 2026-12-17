import Link from "next/link";
import { ArrowDown, ArrowUp } from "lucide-react";
import { type Product } from "@/app/catalog";
import { Garment } from "@/components/garment/Garment";

export function RankingColumn({
  name,
  text,
  items,
  baseline,
  showDelta,
  visible,
}: {
  name: string;
  text: string;
  items: Product[];
  baseline: Product[];
  showDelta: boolean;
  visible: boolean;
}) {
  return (
    <section className={visible ? "visible" : ""}>
      <h2>{name}</h2>
      <p>{text}</p>
      <ol>
        {items.map((p, index) => {
          const delta = baseline.indexOf(p) - index;
          return (
            <li key={p.id}>
              <Link href={"/products?id=" + p.id}>
                <span className="number">{index + 1}</span>
                <Garment product={p} />
                <span>
                  {p.name}
                  <small>${p.price}</small>
                </span>
                {showDelta &&
                  (baseline.indexOf(p) < 0 ? <small>New</small> : delta ? (
                    <span
                      className={delta > 0 ? "up" : "down"}
                      aria-label={
                        (delta > 0 ? "Up " : "Down ") + Math.abs(delta)
                      }
                    >
                      {delta > 0 ? (
                        <ArrowUp size={16} />
                      ) : (
                        <ArrowDown size={16} />
                      )}
                      {Math.abs(delta)}
                    </span>
                  ) : (
                    <span className="number">—</span>
                  ))}
              </Link>
            </li>
          );
        })}
      </ol>
    </section>
  );
}
