"use client";

import { useState } from "react";
import { emptyProfile, type Profile } from "@/app/catalog";
import { Modal } from "@/components/modal/Modal";
import { StyleChoices } from "@/components/style-choices/StyleChoices";

export function FilterModal({
  initialFilters,
  countResults,
  onApply,
  onClose,
}: {
  initialFilters: Profile;
  countResults: (filters: Profile) => number;
  onApply: (filters: Profile) => void;
  onClose: () => void;
}) {
  const [draft, setDraft] = useState(initialFilters);

  return (
    <Modal title="Filters" close={onClose}>
      <StyleChoices values={draft} change={setDraft} />
      <div className="actions">
        <button onClick={() => setDraft(emptyProfile)}>Clear all</button>
        <button
          className="primary"
          onClick={() => {
            onApply(draft);
            onClose();
          }}
        >
          Show results ({countResults(draft)})
        </button>
      </div>
    </Modal>
  );
}
