import Link from "next/link";
import { Modal } from "@/components/modal/Modal";
import { Garment } from "@/components/garment/Garment";
import { resolveItems, type Comparison } from "../api";
import { useShop } from "../store";

export function ShopperStats({
  persona,
  data,
  close,
}: {
  persona: string;
  data: Comparison;
  close: () => void;
}) {
  const { catalog } = useShop();
  const { history, favorites, styles, colors } = data.shopper;
  const warm = data.route === "shopper_tower";
  const tags = [...styles, ...colors];
  const groups = [
    { name: "Recent purchases", ids: [...history].reverse(), used: warm },
    { name: "Recent favorites", ids: favorites, used: !warm && !data.fallback },
  ];

  return (
    <Modal title={persona} close={close}>
      <div className="shopper-stats">
        <section>
          <span className="eyebrow">
            {data.fallback
              ? "Trending products"
              : warm
                ? "Shopper tower"
                : "Preference encoder"}
          </span>
          {data.fallback ? (
            <p>
              All three lists show the most popular pieces from the seven days
              before the model cutoff. Personalization and reranking were
              skipped.
            </p>
          ) : (
            <>
              <p>
                {warm
                  ? "The shopper tower used recent purchases in order. Saved preferences and favorites did not influence this ranking."
                  : "The preference encoder used the available favorites, styles and colors because this shopper has no purchase history."}
              </p>
              <p>
                FAISS found {data.candidate_count} candidates. The neural
                reranker selected {data.reranked.product_ids.length} using
                similarity and recent popularity
                {warm
                  ? ", plus how often the shopper bought each category."
                  : ". Category affinity was zero without purchases."}
              </p>
            </>
          )}
        </section>
        <h3>Style preferences</h3>
        <p>{tags.join(" · ") || "None selected"}</p>
        {groups.map(({ name, ids, used }) => (
          <details key={name}>
            <summary>
              <span>
                {name} ({ids.length})
              </span>
              <small>
                {ids.length ? (used ? "Used" : "Saved only") : "None"}
              </small>
            </summary>
            {ids.length ? (
              <div className="matches">
                {resolveItems(catalog, ids).map((item, i) => (
                  <Link
                    key={i}
                    href={"/products?id=" + item.id}
                    onClick={close}
                  >
                    <Garment product={item} />
                    <span>
                      {item.name}
                      <small>
                        {item.color} · {item.category}
                      </small>
                    </span>
                    <span>${item.price}</span>
                  </Link>
                ))}
              </div>
            ) : (
              <p>No {name.toLowerCase()} for this shopper.</p>
            )}
          </details>
        ))}
      </div>
    </Modal>
  );
}
