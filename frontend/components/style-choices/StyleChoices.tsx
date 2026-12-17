"use client";

import { colors, palette, styles, type Profile } from "@/app/catalog";
import { toggle } from "@/app/store";

export function StyleChoices({
  values,
  change,
}: {
  values: Profile;
  change: (v: Profile) => void;
}) {
  return (
    <>
      <h3>Style</h3>
      <div className="chips">
        {styles.map((s) => (
          <button
            key={s}
            className="pill"
            aria-pressed={values.styles.includes(s)}
            onClick={() =>
              change({ ...values, styles: toggle(values.styles, s) })
            }
          >
            {s}
          </button>
        ))}
      </div>
      <h3>Color</h3>
      <div className="chips">
        {colors.map((c) => (
          <button
            key={c}
            className="pill"
            aria-pressed={values.colors.includes(c)}
            onClick={() =>
              change({ ...values, colors: toggle(values.colors, c) })
            }
          >
            <i style={{ background: palette[c][1] }} />
            {c}
          </button>
        ))}
      </div>
    </>
  );
}
