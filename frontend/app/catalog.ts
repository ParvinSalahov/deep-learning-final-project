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
export type Product = {
  id: string;
  name: string;
  price: number;
  category: Category;
  color: Color;
  shape: Shape;
  style: Style;
  fabric: string;
  description: string;
  popularity: number;
  trending_rank: number;
};
export type Profile = { favorites: string[]; styles: Style[]; colors: Color[] };
export const emptyProfile: Profile = { favorites: [], styles: [], colors: [] };
