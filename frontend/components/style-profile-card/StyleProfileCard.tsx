"use client";

import { SlidersHorizontal } from "lucide-react";

export function StyleProfileCard({
  tags,
  onEdit,
}: {
  tags: string[];
  onEdit: () => void;
}) {
  return (
    <div className="profile">
      <div>
        <h2>Your style</h2>
        <p>
          {tags.length
            ? tags.join("  ·  ")
            : "Pick styles and colors to shape your recommendations."}
        </p>
      </div>
      <button className="control" onClick={onEdit}>
        <SlidersHorizontal size={16} />
        Edit preferences
      </button>
    </div>
  );
}
