"use client";

import Link from "next/link";
import { useSelectedLayoutSegment } from "next/navigation";
import {
  createContext,
  useContext,
  useState,
  useSyncExternalStore,
  type ReactNode,
} from "react";
import {
  ArrowRight,
  Check,
  Heart,
  Search,
  UserRound,
  Menu,
} from "lucide-react";
import { catalog, colors, styles, emptyProfile, type Profile } from "./catalog";
import { Garment } from "@/components/garment/Garment";
import { Modal } from "@/components/modal/Modal";
import { StyleChoices } from "@/components/style-choices/StyleChoices";

const key = "elan-shopper-v1";
let current: Profile | undefined;
const listeners = new Set<() => void>();

function read() {
  if (current) return current;
  try {
    const data = JSON.parse(localStorage.getItem(key) || "{}");
    current = {
      favorites: catalog
        .filter((p) => data.favorites?.includes(p.id))
        .map((p) => p.id),
      colors: colors.filter((c) => data.colors?.includes(c)),
      styles: styles.filter((s) => data.styles?.includes(s)),
    };
  } catch {
    current = emptyProfile;
  }
  return current;
}

function subscribe(refresh: () => void) {
  function reload(event: StorageEvent) {
    if (event.key === key || event.key === null) {
      current = undefined;
      refresh();
    }
  }
  window.addEventListener("storage", reload);
  listeners.add(refresh);
  return () => {
    listeners.delete(refresh);
    window.removeEventListener("storage", reload);
  };
}

export function save(changes: Partial<Profile>) {
  current = { ...read(), ...changes };
  try {
    localStorage.setItem(key, JSON.stringify(current));
  } catch {
    /* Continue with session state if storage is disabled. */
  }
  listeners.forEach((refresh) => refresh());
}

export function toggle<T>(values: T[], item: T) {
  return values.includes(item)
    ? values.filter((x) => x !== item)
    : [...values, item];
}

const Context = createContext({ profile: emptyProfile, edit: () => {} });
export const useShop = () => useContext(Context);

function Preferences({
  profile,
  close,
}: {
  profile: Profile;
  close: () => void;
}) {
  const [draft, set] = useState(profile);
  return (
    <Modal title="Style preferences" close={close}>
      <p>Choose your favorite styles and colors to personalize For You.</p>
      <StyleChoices values={draft} change={set} />
      <div className="actions">
        <button onClick={() => set(emptyProfile)}>Clear all</button>
        <button
          className="primary"
          onClick={() => {
            save({ colors: draft.colors, styles: draft.styles });
            close();
          }}
        >
          Save preferences <Check size={17} />
        </button>
      </div>
    </Modal>
  );
}

function SearchBox({ close }: { close: () => void }) {
  const [query, set] = useState("");
  const results = catalog.filter((p) =>
    [p.name, p.color, p.category, p.style, p.fabric]
      .join(" ")
      .toLowerCase()
      .includes(query.trim().toLowerCase()),
  );
  return (
    <Modal title="Search the collection" close={close}>
      <label className="search">
        <Search size={18} />
        <input
          autoFocus
          placeholder="Search pieces, colors, styles…"
          aria-label="Search products"
          type="search"
          value={query}
          onChange={(e) => set(e.target.value)}
        />
      </label>
      <div className="matches">
        {!results.length && (
          <p>No matches. Try a different color or category.</p>
        )}
        {results.map((p) => (
          <Link href={"/products/" + p.id} key={p.id} onClick={close}>
            <Garment product={p} />
            <span>
              {p.name}
              <small>{p.color}</small>
            </span>
            <span>${p.price}</span>
          </Link>
        ))}
      </div>
    </Modal>
  );
}

const links = [
  ["/", "Shop"],
  ["/for-you", "For You"],
  ["/lab", "Recommendation Lab"],
];

export function Store({ children }: { children: ReactNode }) {
  const segment = useSelectedLayoutSegment();
  const active = segment === "products" || !segment ? "/" : "/" + segment;
  const profile = useSyncExternalStore(subscribe, read, () => emptyProfile);
  const [modal, setModal] = useState("");
  const close = () => setModal("");
  const edit = () => setModal("profile");
  const navigation = links.map(([href, title]) => (
    <Link
      key={href}
      href={href}
      onClick={close}
      aria-current={active === href ? "page" : undefined}
    >
      {title}
    </Link>
  ));
  return (
    <Context.Provider value={{ profile, edit }}>
      <header>
        <div className="wrap bar">
          <button
            className="icon mobile"
            aria-label="Menu"
            onClick={() => setModal("menu")}
          >
            <Menu />
          </button>
          <Link href="/" className="brand">
            ÉLAN
          </Link>
          <nav>{navigation}</nav>
          <div className="tools">
            <button
              className="icon"
              aria-label="Search"
              onClick={() => setModal("search")}
            >
              <Search />
            </button>
            <Link
              className="icon"
              href="/for-you?tab=favorites"
              aria-label={"Favorites (" + profile.favorites.length + ")"}
            >
              <Heart />
              {profile.favorites.length > 0 && (
                <b>{profile.favorites.length}</b>
              )}
            </Link>
            <button
              className="icon desktop"
              aria-label="Style preferences"
              onClick={edit}
            >
              <UserRound />
            </button>
          </div>
        </div>
      </header>
      {modal === "profile" && <Preferences profile={profile} close={close} />}
      {modal === "search" && <SearchBox close={close} />}
      {modal === "menu" && (
        <Modal title="ÉLAN" close={close}>
          <div className="navigation">
            {navigation}
            <button onClick={edit}>Style preferences</button>
          </div>
        </Modal>
      )}
      <main className="wrap">{children}</main>
      <footer className="wrap row">
        <span>ÉLAN · Demo collection</span>
        <Link href="/lab">
          Recommendation Lab <ArrowRight size={16} />
        </Link>
      </footer>
    </Context.Provider>
  );
}
