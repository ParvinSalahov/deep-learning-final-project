"use client";

import { useState } from "react";
import Link from "next/link";
import {
  ArrowDown,
  ArrowUp,
  ChevronDown,
  SlidersHorizontal,
} from "lucide-react";
import { emptyProfile, rank, trending, type Profile } from "@/app/catalog";
import { Garment } from "@/app/garment";
import { useShop } from "@/app/store";

const presets: Record<string, Profile> = {
  "Classic neutrals": {
    favorites: ["01", "09"],
    styles: ["Classic"],
    colors: ["Ivory", "Camel"],
  },
  "Evening wear": {
    favorites: ["02", "11"],
    styles: ["Romantic"],
    colors: ["Burgundy", "Black"],
  },
  "Relaxed weekend": {
    favorites: ["05", "10"],
    styles: ["Casual"],
    colors: ["Blue", "Sage"],
  },
  Guest: emptyProfile,
};

export function LabView() {
  const { profile, edit } = useShop();
  const [persona, setPersona] = useState("My profile");
  const [tab, setTab] = useState(0);
  const selected = presets[persona] ?? profile;
  const { retrieved, reranked } = rank(selected);
  const columns = [
    {
      name: "Trending",
      text: "Most popular across the collection",
      items: trending,
    },
    {
      name: "Retrieval only",
      text: "Closest style, color and category matches",
      items: retrieved,
    },
    {
      name: "Reranked",
      text: "Same 12 matches, adjusted for popularity",
      items: reranked,
    },
  ];
  const noSignals =
    !selected.colors.length &&
    !selected.styles.length &&
    !selected.favorites.length;

  return (
    <>
      <div className="intro">
        <h1>
          Recommendation <em>Lab</em>
        </h1>
      </div>
      <div className="profile lab">
        <div>
          <span className="eyebrow">Mock rankings</span>
          <p>
            {noSignals
              ? "No preferences yet. The shop shows trending pieces. Retrieval starts in catalog order here."
              : "Compare the lists for " +
                [
                  ...selected.styles,
                  ...selected.colors,
                  selected.favorites.length
                    ? selected.favorites.length + " saved"
                    : "",
                ]
                  .filter(Boolean)
                  .join(" · ")}
          </p>
        </div>
        <div className="controls">
          <label className="control sorting">
            {persona}
            <ChevronDown size={17} />
            <select
              aria-label="Shopper profile"
              value={persona}
              onChange={(e) => setPersona(e.target.value)}
            >
              {["My profile", ...Object.keys(presets)].map((k) => (
                <option key={k}>{k}</option>
              ))}
            </select>
          </label>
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
          <section key={col.name} className={tab === i ? "visible" : ""}>
            <h2>{col.name}</h2>
            <p>{col.text}</p>
            <ol>
              {col.items.map((p, index) => {
                const delta = retrieved.indexOf(p) - index;
                return (
                  <li key={p.id}>
                    <Link href={"/products/" + p.id}>
                      <span className="number">{index + 1}</span>
                      <Garment product={p} />
                      <span>
                        {p.name}
                        <small>${p.price}</small>
                      </span>
                      {i === 2 &&
                        (delta ? (
                          <span
                            className={delta > 0 ? "up" : "down"}
                            aria-label={
                              (delta > 0 ? "Up " : "Down ") + Math.abs(delta)
                            }
                          >
                            {delta > 0 ? (
                              <ArrowUp size={14} />
                            ) : (
                              <ArrowDown size={14} />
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
        ))}
      </div>
      <p className="note">
        Arrows show the change in position from retrieval to reranking. These
        simulated results use the mock catalog and your selected profile.
      </p>
    </>
  );
}
