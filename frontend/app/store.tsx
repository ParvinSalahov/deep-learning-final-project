"use client";

import Link from "next/link";
import { useSelectedLayoutSegment } from "next/navigation";
import {
  createContext,
  useContext,
  useState,
  useEffect,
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
import { emptyProfile, type Profile, type Product } from "./catalog";
import { Garment } from "@/components/garment/Garment";
import { Modal } from "@/components/modal/Modal";
import { StyleChoices } from "@/components/style-choices/StyleChoices";

import { api } from "./api";

export function toggle<T>(values: T[], item: T) {
  return values.includes(item)
    ? values.filter((x) => x !== item)
    : [...values, item];
}

const Context = createContext({
  profile: emptyProfile,
  catalog: [] as Product[],
  personas: [] as string[],
  edit: () => {},
  revision: 0,
  saving: false,
  save: async (changes: Partial<Profile>): Promise<boolean> => Boolean(changes),
});
export const useShop = () => useContext(Context);

function Preferences({
  profile,
  close,
}: {
  profile: Profile;
  close: () => void;
}) {
  const [draft, set] = useState(profile);
  const { save, saving } = useShop();
  return (
    <Modal title="Style preferences" close={close}>
      <p>Choose your favorite styles and colors to personalize For You.</p>
      <StyleChoices values={draft} change={set} />
      <div className="actions">
        <button onClick={() => set(emptyProfile)}>Clear all</button>
        <button
          className="primary"
          disabled={saving}
          onClick={async () => {
            if (await save({ colors: draft.colors, styles: draft.styles }))
              close();
          }}
        >
          Save preferences <Check size={16} />
        </button>
      </div>
    </Modal>
  );
}

function SearchBox({ close }: { close: () => void }) {
  const [query, set] = useState("");
  const { catalog } = useShop();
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
          placeholder="Search pieces, colors, styles"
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
        {results.slice(0, 60).map((p) => (
          <Link href={"/products?id=" + p.id} key={p.id} onClick={close}>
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
  const [profile, setProfile] = useState<Profile>(emptyProfile);
  const [catalog, setCatalog] = useState<Product[]>([]);
  const [personas, setPersonas] = useState<string[]>([]);
  const [revision, bump] = useState(0);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  useEffect(() => {
    Promise.all([
      api<Product[]>("catalog"),
      api<Profile & { personas: string[] }>("profile"),
    ])
      .then(([items, shopper]) => {
        setCatalog(items);
        setProfile(shopper);
        setPersonas(shopper.personas);
      })
      .catch(() => setError("Could not load the shop. Please refresh."));
  }, []);

  async function save(changes: Partial<Profile>) {
    if (saving) return false;
    setSaving(true);
    setError("");
    try {
      if (changes.favorites) {
        const id = [...changes.favorites, ...profile.favorites].find(
          (id) =>
            profile.favorites.includes(id) !== changes.favorites!.includes(id),
        );
        if (id)
          await api("favorite", { id, saved: changes.favorites.includes(id) });
      } else await api("preferences", changes);
      setProfile({ ...profile, ...changes });
      bump((n) => n + 1);
      return true;
    } catch {
      setError("Changes could not be saved. Try again.");
      return false;
    } finally {
      setSaving(false);
    }
  }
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
  if (!catalog.length)
    return <main className="empty">{error || "Loading the collection…"}</main>;
  return (
    <Context.Provider
      value={{ profile, edit, catalog, personas, save, saving, revision }}
    >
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
      <main className="wrap">
        {error && <p role="alert">{error}</p>}
        {children}
      </main>
      <footer className="wrap row">
        <span>ÉLAN · Demo collection</span>
        <Link href="/lab">
          Recommendation Lab <ArrowRight size={16} />
        </Link>
      </footer>
    </Context.Provider>
  );
}
