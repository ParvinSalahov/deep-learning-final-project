export const categories = [
  "Tops",
  "Bottoms",
  "Dresses",
  "Outerwear",
  "Accessories",
] as const;
export const styles = [
  "Minimal",
  "Classic",
  "Romantic",
  "Casual",
  "Tailored",
] as const;
export const palette = {
  Ivory: ["#ede5d9", "#fffaf1", "#927b61"],
  Burgundy: ["#f0dce0", "#963d56", "#672039"],
  Camel: ["#eee0cf", "#c78b59", "#774628"],
  Sage: ["#e0e6dc", "#9eac94", "#4d6351"],
  Black: ["#e4e2e0", "#424043", "#1e1b21"],
  Blue: ["#dee6ed", "#7c99b5", "#39546f"],
  Rose: ["#f4e3df", "#e4a7a1", "#944f54"],
  Chocolate: ["#e9dfd7", "#835a48", "#512e20"],
};
export type Color = keyof typeof palette;
export const colors = Object.keys(palette) as Color[];
export type Style = (typeof styles)[number];
export type Category = (typeof categories)[number];
type Shape =
  | "knit"
  | "dress"
  | "bag"
  | "blazer"
  | "jeans"
  | "shirt"
  | "skirt"
  | "coat"
  | "shoe"
  | "tee"
  | "cardigan"
  | "pants";
function product(
  id: string,
  name: string,
  price: number,
  category: Category,
  color: Color,
  shape: Shape,
  style: Style,
  fabric: string,
  description: string,
  popularity: number,
) {
  return {
    id,
    name,
    price,
    category,
    color,
    shape,
    style,
    fabric,
    description,
    popularity,
  };
}
export type Product = ReturnType<typeof product>;

export const catalog = [
  product(
    "01",
    "Cable Knit Sweater",
    89,
    "Tops",
    "Ivory",
    "knit",
    "Classic",
    "Wool and cotton blend",
    "A softly oversized crew neck with braided cable panels, dropped shoulders and deep ribbed cuffs.",
    97,
  ),
  product(
    "02",
    "Satin Slip Dress",
    129,
    "Dresses",
    "Burgundy",
    "dress",
    "Romantic",
    "Viscose satin",
    "A bias-cut midi with delicate straps and a softly draped neckline. The skirt falls just below the calf.",
    91,
  ),
  product(
    "03",
    "Leather Shoulder Bag",
    159,
    "Accessories",
    "Camel",
    "bag",
    "Classic",
    "Grained leather",
    "A crescent silhouette with a curved zip opening, an adjustable shoulder strap and a lined inner pocket.",
    88,
  ),
  product(
    "04",
    "Relaxed Linen Blazer",
    149,
    "Outerwear",
    "Sage",
    "blazer",
    "Tailored",
    "Linen and cotton blend",
    "A single-breasted blazer with soft shoulders, notched lapels and a relaxed fit through the body.",
    99,
  ),
  product(
    "05",
    "Straight Leg Jeans",
    98,
    "Bottoms",
    "Blue",
    "jeans",
    "Casual",
    "Cotton denim",
    "High-rise, five-pocket denim with a straight leg and an ankle-grazing hem.",
    89,
  ),
  product(
    "06",
    "Poplin Shirt",
    69,
    "Tops",
    "Rose",
    "shirt",
    "Tailored",
    "Cotton poplin",
    "A crisp point collar, button cuffs and an easy curved hem that works tucked or loose.",
    83,
  ),
  product(
    "07",
    "Pleated Midi Skirt",
    95,
    "Bottoms",
    "Chocolate",
    "skirt",
    "Romantic",
    "Recycled polyester crepe",
    "Fine pressed pleats open gently from a fitted waistband into a fluid midi hem.",
    79,
  ),
  product(
    "08",
    "Classic Loafers",
    115,
    "Accessories",
    "Black",
    "shoe",
    "Minimal",
    "Smooth leather",
    "An almond toe and a low stacked heel with a stitched apron and a slim penny strap.",
    95,
  ),
  product(
    "09",
    "Belted Trench Coat",
    199,
    "Outerwear",
    "Camel",
    "coat",
    "Classic",
    "Cotton gabardine",
    "A longline trench with a storm flap, double-breasted closure and a removable belt.",
    94,
  ),
  product(
    "10",
    "Ribbed Cotton Tee",
    39,
    "Tops",
    "Sage",
    "tee",
    "Casual",
    "Cotton rib",
    "A close-fitting tee with a round neckline, short sleeves and a fine rib texture.",
    67,
  ),
  product(
    "11",
    "Evening Midi Dress",
    139,
    "Dresses",
    "Black",
    "dress",
    "Minimal",
    "Silk blend",
    "A fluid evening dress with a clean neckline, narrow straps and a softly flared hem.",
    78,
  ),
  product(
    "12",
    "Wide Leg Trousers",
    109,
    "Bottoms",
    "Ivory",
    "pants",
    "Tailored",
    "Linen twill",
    "Front pleats and a structured high waist give these full-length trousers a generous drape.",
    84,
  ),
  product(
    "13",
    "Merino Cardigan",
    99,
    "Tops",
    "Burgundy",
    "cardigan",
    "Classic",
    "Merino wool",
    "A fine-gauge cardigan with a V neckline, tonal buttons and ribbed edges.",
    93,
  ),
  product(
    "14",
    "Everyday Shoulder Bag",
    119,
    "Accessories",
    "Black",
    "bag",
    "Minimal",
    "Pebbled leather",
    "A compact curved bag with a zip closure and a shoulder strap that sits close to the body.",
    85,
  ),
  product(
    "15",
    "Linen Midi Dress",
    119,
    "Dresses",
    "Sage",
    "dress",
    "Casual",
    "Washed linen",
    "A light, sleeveless summer dress with an easy fit and a lined bodice.",
    75,
  ),
  product(
    "16",
    "Boxy Blazer",
    169,
    "Outerwear",
    "Chocolate",
    "blazer",
    "Tailored",
    "Wool twill",
    "An easy straight cut with a single button, traditional lapels and two flap pockets.",
    73,
  ),
  product(
    "17",
    "Fine Knit Sweater",
    79,
    "Tops",
    "Rose",
    "knit",
    "Romantic",
    "Brushed cotton",
    "A textured crew neck with a slightly cropped body and soft, tapered sleeves.",
    74,
  ),
  product(
    "18",
    "Denim Midi Skirt",
    85,
    "Bottoms",
    "Blue",
    "skirt",
    "Casual",
    "Lightweight cotton denim",
    "Soft pleats and a high waist give this denim skirt a relaxed A-line silhouette.",
    62,
  ),
  product(
    "19",
    "Penny Loafers",
    129,
    "Accessories",
    "Burgundy",
    "shoe",
    "Classic",
    "Polished leather",
    "A polished slip-on with an apron seam, cushioned insole and low block heel.",
    80,
  ),
  product(
    "20",
    "Lightweight Trench",
    179,
    "Outerwear",
    "Ivory",
    "coat",
    "Minimal",
    "Cotton canvas",
    "A clean, lightweight layer with a belted waist and generous sleeves for layering.",
    86,
  ),
  product(
    "21",
    "Oxford Shirt",
    75,
    "Tops",
    "Blue",
    "shirt",
    "Classic",
    "Cotton oxford",
    "A softly structured button-up with a neat collar, straight cuffs and a curved tail.",
    82,
  ),
  product(
    "22",
    "Tailored Trousers",
    105,
    "Bottoms",
    "Black",
    "pants",
    "Minimal",
    "Viscose twill",
    "A softly pleated trouser with side pockets and a full, straight leg.",
    92,
  ),
  product(
    "23",
    "Draped Satin Dress",
    145,
    "Dresses",
    "Rose",
    "dress",
    "Romantic",
    "Silk satin",
    "A softly draped bias-cut silhouette with fine straps and a subtle sheen.",
    81,
  ),
  product(
    "24",
    "Soft Knit Cardigan",
    89,
    "Tops",
    "Ivory",
    "cardigan",
    "Casual",
    "Cotton and wool blend",
    "An easy layer with a deep V, a relaxed shoulder and a softly ribbed hem.",
    72,
  ),
];
export const trending = [...catalog]
  .sort((a, b) => b.popularity - a.popularity)
  .slice(0, 12);
export type Profile = { favorites: string[]; styles: Style[]; colors: Color[] };
export const emptyProfile: Profile = { favorites: [], styles: [], colors: [] };

function affinity(a: Product, b: Product) {
  return (
    Number(a.category === b.category) * 3 +
    Number(a.style === b.style) * 2 +
    Number(a.color === b.color) * 2
  );
}
export function similar(item: Product) {
  return catalog
    .filter((p) => p.id !== item.id)
    .sort((a, b) => affinity(b, item) - affinity(a, item))
    .slice(0, 4);
}

// Deterministic demo scores let the store and Lab share one candidate pool.
export function rank(profile: Profile) {
  const liked = catalog.filter((p) => profile.favorites.includes(p.id));
  const candidates = catalog
    .map((p) => {
      const match = Math.max(0, ...liked.map((f) => affinity(p, f)));
      const score =
        match +
        Number(profile.styles.includes(p.style)) * 5 +
        Number(profile.colors.includes(p.color)) * 4;
      return { p, score };
    })
    .sort((a, b) => b.score - a.score)
    .slice(0, 12);
  const weighted = (entry: (typeof candidates)[number]) =>
    entry.score + entry.p.popularity / 12;
  const sorted = [...candidates].sort((a, b) => weighted(b) - weighted(a));
  return {
    retrieved: candidates.map((x) => x.p),
    reranked: sorted.map((x) => x.p),
  };
}
