"use client";
import { useState } from "react";
import { ChartColumn, ChevronDown, SlidersHorizontal } from "lucide-react";
import { useResult, resolveItems, type Comparison } from "../api";
import { useShop } from "../store";
import { ShopperStats } from "./ShopperStats";
import { RankingColumn } from "@/components/ranking-column/RankingColumn";

export default function Lab() {
  const { catalog, personas, revision, edit } = useShop();
  const [persona, setPersona] = useState("My profile");
  const [showStats, setShowStats] = useState(false);
  const [tab, setTab] = useState(0);
  const query =
    persona === "My profile" ? "" : "?persona=" + encodeURIComponent(persona);
  const result = useResult<Comparison>("compare" + query, revision);
  const data = result?.data;
  const columns = (["trending", "retrieval", "reranked"] as const).map(
    (key, i) => ({
      name: ["Trending", "Retrieval only", "Reranked"][i],
      text: data?.fallback
        ? "Trending fallback"
        : (data?.[key].latency_ms.toFixed(2) ?? "–") + " ms model time",
      items: resolveItems(catalog, data?.[key].product_ids ?? []),
    }),
  );
  return (
    <>
      <div className="intro">
        <h1>
          Recommendation <em>Lab</em>
        </h1>
      </div>
      <div className="profile lab">
        <div>
          <span className="eyebrow">Live recommendations</span>
          <p aria-live="polite">
            {result?.error ||
              (!data
                ? "Loading rankings…"
                : data.fallback
                  ? "No shopper signals. All columns show trending pieces. Select a demo shopper to compare."
                  : (data.route === "shopper_tower"
                      ? "Purchase history"
                      : "Preferences and favorites") +
                    " · " +
                    data.candidate_count +
                    " candidates · " +
                    result.ms?.toFixed(0) +
                    " ms round trip")}
          </p>
        </div>
        <div className="controls">
          <label className="control sorting">
            {persona}
            <ChevronDown size={16} />
            <select
              aria-label="Shopper profile"
              value={persona}
              onChange={(e) => setPersona(e.target.value)}
            >
              {["My profile", ...personas, "Guest"].map((k) => (
                <option key={k}>{k}</option>
              ))}
            </select>
          </label>
          <button
            className="control"
            disabled={!data?.shopper}
            aria-haspopup="dialog"
            onClick={() => setShowStats(true)}
          >
            <ChartColumn size={16} />
            View stats
          </button>
          <button
            className="control"
            onClick={() => {
              setPersona("My profile");
              edit();
            }}
          >
            <SlidersHorizontal size={16} />
            Edit my style
          </button>
        </div>
      </div>
      {showStats && data?.shopper && (
        <ShopperStats persona={persona} data={data} close={() => setShowStats(false)} />
      )}
      <div className="tabs lab-tabs">
        {columns.map((c, i) => (
          <button
            aria-pressed={tab === i}
            key={c.name}
            onClick={() => setTab(i)}
          >
            {c.name}
          </button>
        ))}
      </div>
      <div className="compare">
        {columns.map((col, i) => (
          <RankingColumn
            key={col.name}
            name={col.name}
            text={col.text}
            items={col.items}
            baseline={columns[1].items}
            showDelta={i === 2 && !data?.fallback}
            visible={tab === i}
          />
        ))}
      </div>
      <p className="note">
        Arrows track movement within the top 12. New means the piece entered the
        top 12 after reranking. Model times cover computation only. The round
        trip includes all three lists.
      </p>
      <section className="offline">
        <h2>Offline results</h2>
        <p>
          H&amp;M test week · 68,984 shoppers. The live demo above uses
          synthetic data.
        </p>
        <table>
          <thead>
            <tr>
              <th>Method</th>
              <th>NDCG@12</th>
              <th>MAP@12</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Trending</td>
              <td>0.01576</td>
              <td>0.00875</td>
            </tr>
            <tr>
              <td>Retrieval</td>
              <td>0.02628</td>
              <td>0.01484</td>
            </tr>
            <tr>
              <td>Reranked</td>
              <td>0.02200</td>
              <td>0.01248</td>
            </tr>
          </tbody>
        </table>
        <p>
          HNSW retrieval reached 23.12% Recall@200. Reranking lowered NDCG@12 by
          16.3%.
        </p>
        <p>
          In simulated onboarding for 63,412 shoppers, Recall@200 was 18.20% for
          trending, 3.45% for category matching and 2.88% for the preference
          encoder.
        </p>
      </section>
    </>
  );
}
